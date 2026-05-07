"""Specialized agent for ranking/window function queries.

Handles patterns like:
- "Top N per group" → ROW_NUMBER() OVER (PARTITION BY ... ORDER BY ...)
- "Latest per entity" → ROW_NUMBER() partitioned by entity, ordered by date DESC
- "Nth highest/lowest" → DENSE_RANK() or subquery approach
- Simple "top N" → ORDER BY + LIMIT
"""
from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

from ..contracts import (
    Evidence,
    FilterSpec,
    JoinSpec,
    OrderSpec,
    SelectExpr,
    Spec,
    Task,
)

if TYPE_CHECKING:
    from ..llm import LLMClient
    from ..model_registry import ModelRegistry
    from ..schema_types import SchemaGraph

logger = logging.getLogger("nl2sql")


def _cte_output_aliases(select_columns: list[str]) -> list[str]:
    """Choose stable output names for ranked CTE projections."""
    aliases: list[str] = []
    used: dict[str, int] = {}
    for idx, column in enumerate(select_columns, 1):
        base = column.split(".")[-1] if column and column != "*" else f"col_{idx}"
        alias = base
        if alias.lower() in used:
            alias = column.replace(".", "_")
        while alias.lower() in used:
            alias = f"{alias}_{idx}"
        used[alias.lower()] = 1
        aliases.append(alias)
    return aliases

_RANKING_PROMPT = """\
You are an expert at SQL ranking and window function queries.

The user's question requires ranking, ordering, or selecting top/bottom rows.
Analyze the question and produce a structured ranking strategy.

DATABASE SCHEMA:
{schema_detail}

QUESTION: {question}

{dialect_guidance}

Identify the ranking pattern and output JSON:
{{
  "strategy": "top_n_simple" | "top_n_per_group" | "nth_value" | "latest_per_entity",
  "select_columns": ["table.column", ...],
  "from_table": "main_table",
  "joins": [
    {{"table": "...", "join_type": "INNER", "on_left": "...", "on_right": "..."}}
  ],
  "partition_columns": ["table.column"],
  "order_columns": ["table.column"],
  "order_direction": "DESC" | "ASC",
  "n_value": 1,
  "where_filters": [
    {{"column": "...", "op": "...", "value": "..."}}
  ],
  "reasoning": "brief explanation"
}}

Rules:
1. "top N" / "highest N" → strategy=top_n_simple, n_value=N
2. "top N per group" / "best X for each Y" → strategy=top_n_per_group
3. "Nth highest/lowest" / "2nd largest" → strategy=nth_value
4. "latest/most recent per" → strategy=latest_per_entity
5. For top_n_per_group and latest_per_entity, use ROW_NUMBER() window function
6. For nth_value, use DENSE_RANK() or ORDER BY + LIMIT + OFFSET
7. For top_n_simple, just use ORDER BY + LIMIT
8. partition_columns: columns to PARTITION BY (empty for simple top N)
9. order_columns: columns to ORDER BY within the window/result

Return JSON only, no markdown.
"""


def _build_schema_detail(schema_graph: "SchemaGraph", evidence: Evidence) -> str:
    """Build schema detail string for prompt."""
    lines = []
    for table_name in evidence.tables:
        table = schema_graph.get_table(table_name)
        if table:
            cols = ", ".join(table.columns)
            lines.append(f"  {table_name}: {cols}")
    # Add FK info
    fk_lines = []
    tables_lower = {t.lower() for t in evidence.tables}
    for fk in schema_graph.foreign_keys:
        if fk.from_table.lower() in tables_lower or fk.to_table.lower() in tables_lower:
            fk_lines.append(f"  FK: {fk.from_table}.{fk.from_column} -> {fk.to_table}.{fk.to_column}")
    if fk_lines:
        lines.append("Foreign Keys:")
        lines.extend(fk_lines)
    return "\n".join(lines)


def build_ranking_spec(
    task: Task,
    evidence: Evidence,
    schema_graph: "SchemaGraph",
    llm: Optional["LLMClient"] = None,
    registry: Optional["ModelRegistry"] = None,
) -> Spec:
    """Build a Spec for ranking queries using window functions.

    Raises:
        RuntimeError: If the LLM fails to produce a valid ranking spec.
    """
    # Resolve provider
    complete_json = None
    if registry is not None:
        from ..model_registry import ModelRole
        provider = registry.get_with_fallback(ModelRole.REASONER)
        complete_json = provider.complete_json
    elif llm is not None:
        complete_json = llm.complete_json

    if complete_json is None:
        raise RuntimeError("ranking agent requires an LLM")

    from ..dialect_guidance import get_dialect_guidance
    dialect_hint = get_dialect_guidance(task.dialect)
    schema_detail = _build_schema_detail(schema_graph, evidence)

    prompt = _RANKING_PROMPT.format(
        schema_detail=schema_detail,
        question=task.question,
        dialect_guidance=dialect_hint,
    )

    payload = complete_json(prompt)
    logger.debug("ranking agent response: %s", payload)

    strategy = str(payload.get("strategy", "top_n_simple"))
    select_cols = [str(c) for c in payload.get("select_columns", [])]
    from_table = str(payload.get("from_table", evidence.tables[0] if evidence.tables else ""))
    n_value = int(payload.get("n_value", 1))
    order_cols = [str(c) for c in payload.get("order_columns", [])]
    order_dir = str(payload.get("order_direction", "DESC")).upper()
    partition_cols = [str(c) for c in payload.get("partition_columns", [])]
    reasoning = str(payload.get("reasoning", ""))

    # Parse joins
    joins = []
    for j in payload.get("joins", []):
        if isinstance(j, dict):
            joins.append(JoinSpec(
                table=str(j.get("table", "")),
                join_type=str(j.get("join_type", "INNER")),
                on_left=str(j.get("on_left", "")),
                on_right=str(j.get("on_right", "")),
            ))

    # Parse where filters
    where = []
    for f in payload.get("where_filters", []):
        if isinstance(f, dict):
            where.append(FilterSpec(
                column=str(f.get("column", "")),
                op=str(f.get("op", "=")),
                value=str(f.get("value", "")),
            ))

    # Build select expressions
    select_exprs = [SelectExpr(column=c) for c in select_cols] if select_cols else [SelectExpr(column="*")]

    # Build order_by
    order_by = [OrderSpec(column=c, direction=order_dir) for c in order_cols]

    if strategy == "top_n_simple":
        # Simple: ORDER BY + LIMIT
        return Spec(
            select=select_exprs,
            from_tables=[from_table],
            joins=joins,
            where=where,
            order_by=order_by,
            limit=n_value,
            intent_summary=reasoning or f"Top {n_value} by {', '.join(order_cols)}",
        )

    if strategy in ("top_n_per_group", "latest_per_entity"):
        # Build a CTE with ROW_NUMBER() window function
        partition_clause = ", ".join(partition_cols) if partition_cols else ""
        order_clause = ", ".join(f"{c} {order_dir}" for c in order_cols) if order_cols else ""
        output_aliases = _cte_output_aliases(select_cols)

        window_expr = "ROW_NUMBER() OVER ("
        if partition_clause:
            window_expr += f"PARTITION BY {partition_clause} "
        if order_clause:
            window_expr += f"ORDER BY {order_clause}"
        window_expr += ") AS rn"

        ranked_projection = []
        for expr, alias in zip(select_exprs, output_aliases):
            if expr.column == "*":
                ranked_projection.append("*")
            else:
                ranked_projection.append(f"{expr.column} AS {alias}")
        ranked_projection.append(window_expr)

        from ..contracts import CTESpec
        cte_sql_parts = [f"SELECT {', '.join(ranked_projection)}"]
        cte_sql_parts.append(f"FROM {from_table}")
        for j in joins:
            cte_sql_parts.append(f"{j.join_type} JOIN {j.table} ON {j.on_left} = {j.on_right}")
        if where:
            where_parts = []
            for f in where:
                if f.value.replace(".", "").replace("-", "").isdigit():
                    where_parts.append(f"{f.column} {f.op} {f.value}")
                else:
                    where_parts.append(f"{f.column} {f.op} '{f.value}'")
            cte_sql_parts.append(f"WHERE {' AND '.join(where_parts)}")

        cte = CTESpec(
            name="ranked",
            raw_sql=" ".join(cte_sql_parts),
        )

        # Final spec selects from CTE with rn filter
        final_select = [SelectExpr(column=alias) for alias in output_aliases] if output_aliases else [SelectExpr(column="*")]
        return Spec(
            select=final_select,
            from_tables=["ranked"],
            where=[FilterSpec(column="rn", op="<=", value=str(n_value))],
            ctes=[cte],
            intent_summary=reasoning or f"Top {n_value} per {', '.join(partition_cols)}",
        )

    if strategy == "nth_value":
        # Use DENSE_RANK or ORDER BY + LIMIT 1 OFFSET N-1
        # For SQLite compatibility, use ORDER BY + LIMIT/OFFSET
        return Spec(
            select=select_exprs,
            from_tables=[from_table],
            joins=joins,
            where=where,
            order_by=order_by,
            limit=1,
            offset=max(n_value - 1, 0),
            assumptions=[f"Using ORDER BY + LIMIT 1 OFFSET {max(n_value - 1, 0)} for Nth value"],
            intent_summary=reasoning or f"Nth value (N={n_value}) by {', '.join(order_cols)}",
        )

    # Default fallback
    return Spec(
        select=select_exprs,
        from_tables=[from_table],
        joins=joins,
        where=where,
        order_by=order_by,
        limit=n_value if n_value > 0 else None,
        intent_summary=reasoning or "Ranking query",
    )
