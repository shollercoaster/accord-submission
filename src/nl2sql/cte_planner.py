"""Simplified two-stage CTE planner.

Stage 1: Plan query outline (needs CTEs? what structure?)
Stage 2: Generate Spec for each CTE using existing spec agent
Stage 3: Assemble into final SQL

Replaces the over-engineered query_decomposer.py with ~260 LOC.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .contracts import Spec, Task
    from .llm import LLMClient
    from .schema_types import SchemaGraph

logger = logging.getLogger("nl2sql")


# --- Data Structures ---

@dataclass
class CTEOutline:
    """Lightweight CTE plan - just structure, no full spec yet."""
    name: str                    # e.g., "customer_orders"
    purpose: str                 # NL: "Join customers, orders, payments and aggregate per customer"
    tables: List[str]            # ["customers", "orders", "order_payments"]
    depends_on: List[str]        # [""] or ["previous_cte"]
    output_hint: str             # "customer_id, order_count, total_payment"


@dataclass
class QueryOutline:
    """High-level query structure."""
    needs_ctes: bool
    reasoning: str               # Why CTEs are/aren't needed
    ctes: List[CTEOutline]       # In dependency order
    final_purpose: str           # What the main SELECT does
    final_tables: List[str]      # Tables/CTEs for main query


# --- Single-Shot CTE Generation (New Approach) ---

_DIRECT_CTE_PROMPT = """\
Generate a complete SQL query (with CTEs only when needed) for this question.

QUESTION:
{question}

DATABASE SCHEMA:
{schema}

{external_knowledge}

DIALECT: {dialect}
{dialect_guidance}
{schema_context}

Requirements:
1. Use ONLY tables and columns that exist in the schema.
2. Use the minimum number of CTEs required for correctness and readability.
3. Keep each CTE focused on one reusable intermediate result.
4. Preserve the exact intent of the question, including filters, grouping, ordering, and limits.
5. Prefer explicit, deterministic SQL over ambiguous shortcuts.
6. Do not assume any dataset-specific conventions (table names, id naming, or fixed business logic) unless explicitly present in schema or external knowledge.

General examples (schema-agnostic):
1. Exclusion pattern:
   WITH excluded AS (SELECT entity_id FROM bridge WHERE condition)
   SELECT e.name FROM entity e
   WHERE e.entity_id NOT IN (SELECT entity_id FROM excluded)

2. Top-per-group pattern:
   WITH base AS (...),
        ranked AS (
          SELECT grp, metric, ROW_NUMBER() OVER (PARTITION BY grp ORDER BY metric DESC) AS rn
          FROM base
        )
   SELECT grp, metric FROM ranked WHERE rn = 1

Output JSON:
{{
  "reasoning": "brief explanation of query strategy and assumptions",
  "sql": "complete executable SQL"
}}

Return JSON only.
"""


def _dialect_cte_guidance(dialect: str) -> str:
    from .dialect_guidance import get_dialect_guidance
    return get_dialect_guidance(dialect)


def _schema_context_guidance(schema_graph: Optional["SchemaGraph"]) -> str:
    if schema_graph is None:
        return "Schema context:\n- No parsed schema graph available; rely strictly on provided schema text."

    lines = [
        "Schema context:",
        "- Use foreign keys to drive join conditions; avoid joining solely by similar column names.",
        "- Use declared primary keys for entity-level identity unless question requires another key.",
    ]

    id_pairs: List[str] = []
    for table in schema_graph.tables.values():
        cols_by_lower = {col.lower(): col for col in table.columns}
        for lower_col, original_col in cols_by_lower.items():
            if not lower_col.endswith("_unique_id"):
                continue
            base = lower_col[: -len("_unique_id")]
            plain = f"{base}_id"
            if plain in cols_by_lower:
                id_pairs.append(
                    f"{table.name}.{cols_by_lower[plain]} and {table.name}.{original_col}"
                )

    if id_pairs:
        lines.append("- Identifier pairs found (choose based on question semantics and key usage):")
        for pair in id_pairs[:8]:
            lines.append(f"  - {pair}")

    return "\n".join(lines)


def generate_cte_sql_direct(
    question: str,
    schema_text: str,
    llm: "LLMClient",
    external_knowledge: Optional[str] = None,
    dialect: str = "sqlite",
    schema_graph: Optional["SchemaGraph"] = None,
) -> Optional[str]:
    """Generate complete CTE SQL in one shot with full context."""
    from .knowledge_extractor import extract_rules_for_prompt
    
    knowledge_section = ""
    if external_knowledge:
        # First, try to extract structured rules (like RFM CASE WHEN)
        extracted_rules = extract_rules_for_prompt(external_knowledge)
        if extracted_rules:
            # Don't include full external knowledge - extracted rules + example are sufficient
            # This saves ~2400 chars of context for longer responses
            knowledge_section = extracted_rules
        else:
            knowledge_section = f"EXTERNAL KNOWLEDGE:\n{external_knowledge}\n"
    
    prompt = _DIRECT_CTE_PROMPT.format(
        question=question,
        schema=schema_text,
        external_knowledge=knowledge_section,
        dialect=dialect,
        dialect_guidance=_dialect_cte_guidance(dialect),
        schema_context=_schema_context_guidance(schema_graph),
    )
    
    result = llm.complete_json(prompt)
    if result is None:
        logger.warning("Direct CTE generation returned None")
        return None
    
    if isinstance(result, dict):
        sql = result.get("sql", "")
        reasoning = result.get("reasoning", "")
        if reasoning:
            logger.info("CTE reasoning: %s", reasoning[:100])
        if sql:
            # Clean up escaped newlines
            sql = sql.replace("\\n", "\n")
            return sql
    
    return None


# --- Stage 1: Outline Planning (Original Approach) ---

_OUTLINE_PROMPT = """\
Analyze this question and determine if it needs CTEs (WITH clauses).

QUESTION: {question}

SCHEMA:
{schema}

{external_knowledge}

Questions that typically NEED CTEs:
- Multi-step calculations (calculate X, then use X to find Y)
- Window functions (ranking, running totals, NTILE, ROW_NUMBER)
- Same aggregation referenced multiple times (e.g., compare to MAX)
- Pivot/unpivot patterns
- Complex date calculations reused

Questions that DON'T need CTEs:
- Simple SELECT with JOINs and filters
- Single aggregation with GROUP BY
- Basic ORDER BY / LIMIT

Output JSON:
{{
  "needs_ctes": true or false,
  "reasoning": "brief explanation of why CTEs are/aren't needed",
  "ctes": [
    {{
      "name": "descriptive_cte_name",
      "purpose": "natural language description of what this CTE computes",
      "tables": ["table1", "table2"],
      "depends_on": ["previous_cte_name"] or [],
      "output_hint": "column1, column2, column3"
    }}
  ],
  "final_purpose": "what the main query does with the CTEs/tables",
  "final_tables": ["cte_name"] or ["table_name"]
}}

Rules:
1. CTEs must be in dependency order (dependencies listed before dependents)
2. Use descriptive CTE names (e.g., "customer_metrics" not "cte1")
3. output_hint should list expected columns, not full expressions
4. For simple queries, set needs_ctes=false and empty ctes array
"""


def plan_query_outline(
    question: str,
    schema_text: str,
    llm: "LLMClient",
    external_knowledge: Optional[str] = None,
) -> QueryOutline:
    """Determine if CTEs needed and plan structure."""
    knowledge_section = ""
    if external_knowledge:
        knowledge_section = f"EXTERNAL KNOWLEDGE:\n{external_knowledge}\n"
    
    prompt = _OUTLINE_PROMPT.format(
        question=question,
        schema=schema_text,
        external_knowledge=knowledge_section,
    )
    
    result = llm.complete_json(prompt)
    if result is None:
        logger.warning("Outline planning returned None, assuming no CTEs needed")
        return QueryOutline(
            needs_ctes=False,
            reasoning="Failed to parse outline",
            ctes=[],
            final_purpose=question,
            final_tables=[],
        )
    
    return _parse_outline(result)


def _parse_outline(data: dict) -> QueryOutline:
    """Parse LLM output into QueryOutline."""
    if not isinstance(data, dict):
        logger.warning("_parse_outline received non-dict: %s", type(data))
        return QueryOutline(
            needs_ctes=False,
            reasoning="Failed to parse outline",
            ctes=[],
            final_purpose="",
            final_tables=[],
        )
    ctes = []
    for cte_data in data.get("ctes", []):
        ctes.append(CTEOutline(
            name=cte_data.get("name", ""),
            purpose=cte_data.get("purpose", ""),
            tables=cte_data.get("tables", []),
            depends_on=cte_data.get("depends_on", []),
            output_hint=cte_data.get("output_hint", ""),
        ))
    
    return QueryOutline(
        needs_ctes=data.get("needs_ctes", False),
        reasoning=data.get("reasoning", ""),
        ctes=ctes,
        final_purpose=data.get("final_purpose", ""),
        final_tables=data.get("final_tables", []),
    )


# --- Stage 2: Per-CTE Spec Generation ---

_CTE_SPEC_PROMPT = """\
Generate a SQL query specification for this CTE (Common Table Expression).

CTE NAME: {cte_name}
PURPOSE: {purpose}
EXPECTED OUTPUT COLUMNS: {output_hint}

DATABASE SCHEMA:
{schema}

{available_ctes}

Output a JSON specification:
{{
  "intent_summary": "brief description",
  "select": [
    {{"column": "table.column_name", "aggregation": null, "alias": "output_name"}}
  ],
  "from_tables": ["table_name"],
  "joins": [
    {{"table": "table2", "join_type": "INNER", "on_left": "table1.col", "on_right": "table2.col"}}
  ],
  "where": [],
  "group_by": [],
  "having": [],
  "order_by": [],
  "limit": null,
  "distinct": false
}}

CRITICAL RULES:
1. "column" should be a simple table.column reference (e.g., "orders.customer_id")
2. For computed values, prefer the BASE column and use the "aggregation" field:
   - SUM of payment: {{"column": "payments.amount", "aggregation": "SUM", "alias": "total"}}
   - COUNT rows: {{"column": "*", "aggregation": "COUNT", "alias": "count"}}
   - MAX date: {{"column": "orders.date", "aggregation": "MAX", "alias": "last_date"}}
3. Expressions in "column" are allowed ONLY for date arithmetic or full-name concatenation
   and MUST have an alias
4. Do NOT invent columns - use only the schema above
5. Each join must have DIFFERENT tables - don't join same table multiple times
6. CTEs typically don't need ORDER BY or LIMIT
7. Each SELECT column MUST have a UNIQUE alias - no duplicate names
8. For date arithmetic, use functions compatible with the current SQL dialect.
   Avoid hardcoding one dialect's date-function style when another dialect is in use.
"""


def build_cte_spec(
    cte: CTEOutline,
    schema_text: str,
    available_ctes: Dict[str, "Spec"],
    llm: "LLMClient",
) -> "Spec":
    """Generate Spec for a single CTE."""
    
    # Build context for available CTEs
    cte_context = ""
    if available_ctes:
        cte_context = "AVAILABLE CTEs (can be used as tables):\n"
        for name, spec in available_ctes.items():
            cols = ", ".join(
                s.alias or (s.column.split(".")[-1] if s.column else "*")
                for s in spec.select
            )
            cte_context += f"  - {name}: ({cols})\n"
    
    prompt = _CTE_SPEC_PROMPT.format(
        cte_name=cte.name,
        purpose=cte.purpose,
        output_hint=cte.output_hint,
        schema=schema_text,
        available_ctes=cte_context,
    )
    
    result = llm.complete_json(prompt)
    if result is None:
        logger.warning("CTE spec generation returned None for %s", cte.name)
        return _fallback_cte_spec(cte)
    
    return _parse_spec(result)


def _fallback_cte_spec(cte: CTEOutline) -> "Spec":
    """Fallback spec when LLM fails."""
    from .contracts import Spec, SelectExpr
    
    table = cte.tables[0] if cte.tables else "dual"
    return Spec(
        select=[SelectExpr(column="*")],
        from_tables=[table],
        intent_summary=cte.purpose,
    )


# --- Final Query Spec ---

_FINAL_SPEC_PROMPT = """\
Generate the final SELECT query using ONLY these CTEs.

QUESTION: {question}
PURPOSE: {purpose}

THE ONLY AVAILABLE TABLES ARE THESE CTEs:
{cte_descriptions}

CRITICAL: You MUST use one of these CTE names in from_tables: {cte_names}

Output a JSON specification:
{{
  "intent_summary": "brief description",
  "select": [
    {{"column": "cte_name.column_name", "aggregation": null, "alias": "output_name"}}
  ],
  "from_tables": ["one_of_the_cte_names_above"],
  "joins": [],
  "where": [],
  "group_by": [],
  "having": [],
  "order_by": [{{"column": "column_name", "direction": "DESC"}}],
  "limit": null,
  "distinct": false
}}

RULES:
1. from_tables MUST contain ONLY names from the CTE list above
2. "column" must reference columns from those CTEs (cte_name.column_name)
3. Add ORDER BY and LIMIT if question asks for "top N", "highest", "best"
4. Expressions in "column" are allowed ONLY for full-name concatenation or date arithmetic
   and MUST have an alias
5. Do NOT invent new table names - use only the CTEs listed above
"""


def build_final_spec(
    outline: QueryOutline,
    cte_specs: Dict[str, "Spec"],
    question: str,
    llm: "LLMClient",
) -> "Spec":
    """Generate Spec for the final SELECT."""
    from .contracts import Spec, SelectExpr
    
    # Build CTE descriptions
    cte_names = list(cte_specs.keys())
    cte_desc = ""
    for name, spec in cte_specs.items():
        cols = ", ".join(
            s.alias or (s.column.split(".")[-1] if s.column else "*")
            for s in spec.select
        )
        cte_desc += f"  - {name}: ({cols})\n"
    
    prompt = _FINAL_SPEC_PROMPT.format(
        question=question,
        purpose=outline.final_purpose,
        cte_descriptions=cte_desc,
        cte_names=", ".join(cte_names),
    )
    
    result = llm.complete_json(prompt)
    if result is None:
        logger.warning("Final spec generation returned None")
        # Fallback: SELECT * FROM last CTE
        last_cte = cte_names[-1] if cte_names else "result"
        return Spec(
            select=[SelectExpr(column="*")],
            from_tables=[last_cte],
            intent_summary=outline.final_purpose,
        )
    
    spec = _parse_spec(result)
    
    # Validate that from_tables uses CTE names
    valid_tables = []
    for table in spec.from_tables:
        if table in cte_names:
            valid_tables.append(table)
        else:
            logger.warning("Final spec references unknown table '%s', using last CTE", table)
            if cte_names:
                valid_tables.append(cte_names[-1])
    
    if not valid_tables and cte_names:
        valid_tables = [cte_names[-1]]
    
    # Return spec with corrected from_tables
    from .contracts import Spec
    return Spec(
        select=spec.select,
        from_tables=valid_tables,
        joins=spec.joins,
        where=spec.where,
        group_by=spec.group_by,
        having=spec.having,
        order_by=spec.order_by,
        limit=spec.limit,
        distinct=spec.distinct,
        intent_summary=spec.intent_summary,
    )


def _parse_spec(data) -> "Spec":
    """Parse JSON into Spec dataclass."""
    from .contracts import (
        Spec, SelectExpr, JoinSpec, FilterSpec, OrderSpec
    )
    
    # Handle case where data is not a dict
    if not isinstance(data, dict):
        logger.warning("_parse_spec received non-dict: %s", type(data))
        return Spec(
            select=[SelectExpr(column="*")],
            intent_summary="parse error",
        )
    
    def _coerce_str_list(items) -> List[str]:
        result: List[str] = []
        for item in items or []:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict):
                col = item.get("column") or item.get("name")
                if isinstance(col, str):
                    result.append(col)
        return result

    select: List[SelectExpr] = []
    for s in data.get("select", []):
        if not isinstance(s, dict):
            continue
        agg = s.get("aggregation")
        # Filter out string "null" which LLMs sometimes output
        if agg in (None, "null", "NULL", "None", ""):
            agg = None
        alias = s.get("alias")
        if alias in (None, "null", "NULL", "None", ""):
            alias = None
        select.append(SelectExpr(
            column=s.get("column", "*"),
            aggregation=agg,
            alias=alias,
            distinct=s.get("distinct", False),
        ))
    
    joins = []
    for j in data.get("joins", []):
        if not isinstance(j, dict):
            continue
        joins.append(JoinSpec(
            table=j.get("table", ""),
            join_type=j.get("join_type", "INNER"),
            on_left=j.get("on_left", ""),
            on_right=j.get("on_right", ""),
        ))
    
    where = []
    for f in data.get("where", []):
        if not isinstance(f, dict):
            continue
        where.append(FilterSpec(
            column=f.get("column", ""),
            op=f.get("op", "="),
            value=str(f.get("value", "")),
            value_type=f.get("value_type", "literal"),
        ))
    
    having = []
    for f in data.get("having", []):
        if not isinstance(f, dict):
            continue
        having.append(FilterSpec(
            column=f.get("column", ""),
            op=f.get("op", "="),
            value=str(f.get("value", "")),
            value_type=f.get("value_type", "literal"),
        ))
    
    order_by = []
    for o in data.get("order_by", []):
        if not isinstance(o, dict):
            continue
        order_by.append(OrderSpec(
            column=o.get("column", ""),
            direction=o.get("direction", "ASC"),
        ))
    
    return Spec(
        select=select,
        from_tables=_coerce_str_list(data.get("from_tables", [])),
        joins=joins,
        where=where,
        group_by=_coerce_str_list(data.get("group_by", [])),
        having=having,
        order_by=order_by,
        limit=data.get("limit"),
        distinct=data.get("distinct", False),
        intent_summary=data.get("intent_summary", ""),
    )


def _select_output_names(spec: "Spec") -> List[str]:
    names: List[str] = []
    for idx, expr in enumerate(spec.select):
        if expr.alias:
            names.append(expr.alias)
        elif expr.column == "*":
            names.append(f"col_{idx + 1}")
        elif "." in expr.column:
            names.append(expr.column.split(".")[-1])
        else:
            names.append(expr.column)
    return names


def _validate_cte_accord(spec: "Spec", schema_graph: Optional["SchemaGraph"]) -> bool:
    if schema_graph is None:
        return True

    try:
        from .blocks.decompose import decompose_to_blocks

        sequence = decompose_to_blocks(spec, schema_graph)
        sequence.type_check()
        return True
    except Exception as exc:
        logger.warning("CTE accord validation failed: %s", exc)
        return False


def build_cte_accord(
    task: "Task",
    evidence,
    schema_text: str,
    schema_graph: Optional["SchemaGraph"],
    llm: Optional["LLMClient"] = None,
    registry=None,
) -> Optional["Spec"]:
    """Build a validated accord with explicit CTE decomposition when needed.

    Returns None when the planner decides a CTE decomposition is unnecessary
    or when the decomposition cannot be validated.
    """
    provider = None
    if registry is not None:
        from .model_registry import ModelRole

        provider = registry.get_with_fallback(ModelRole.REASONER)
    elif llm is not None:
        provider = llm

    if provider is None:
        return None

    from .contracts import Spec

    direct_sql = generate_cte_sql_direct(
        task.question,
        schema_text,
        provider,
        external_knowledge=(task.meta or {}).get("external_knowledge"),
        dialect=task.dialect,
        schema_graph=schema_graph,
    )
    if direct_sql:
        try:
            from .sql_to_spec import UnsupportedSQLForSpec, parse_sql_to_spec

            direct_accord = parse_sql_to_spec(direct_sql, dialect=task.dialect)
            direct_accord = Spec(
                select=direct_accord.select,
                from_tables=direct_accord.from_tables,
                joins=direct_accord.joins,
                where=direct_accord.where,
                group_by=direct_accord.group_by,
                having=direct_accord.having,
                order_by=direct_accord.order_by,
                limit=direct_accord.limit,
                offset=direct_accord.offset,
                distinct=direct_accord.distinct,
                ctes=direct_accord.ctes,
                assumptions=[*direct_accord.assumptions, "direct CTE generation passed accord conversion"],
                ambiguities=direct_accord.ambiguities,
                intent_summary=direct_accord.intent_summary or "parsed from direct CTE SQL",
            )
            if direct_accord.ctes and _validate_cte_accord(direct_accord, schema_graph):
                return direct_accord
        except (RuntimeError, UnsupportedSQLForSpec) as exc:
            logger.info("direct CTE accord conversion failed, falling back to staged planner: %s", exc)

    outline = plan_query_outline(
        task.question,
        schema_text,
        provider,
        external_knowledge=(task.meta or {}).get("external_knowledge"),
    )
    if not outline.needs_ctes or not outline.ctes:
        return None

    cte_specs: Dict[str, "Spec"] = {}
    for cte in outline.ctes:
        cte_spec = build_cte_spec(cte, schema_text, cte_specs, provider)
        cte_specs[cte.name] = cte_spec

    final_spec = build_final_spec(outline, cte_specs, task.question, provider)

    from .contracts import CTESpec

    contract_ctes = [
        CTESpec(
            name=name,
            spec=cte_spec,
            columns=_select_output_names(cte_spec),
        )
        for name, cte_spec in cte_specs.items()
    ]
    accord = Spec(
        select=final_spec.select,
        from_tables=final_spec.from_tables,
        joins=final_spec.joins,
        where=final_spec.where,
        group_by=final_spec.group_by,
        having=final_spec.having,
        order_by=final_spec.order_by,
        limit=final_spec.limit,
        offset=final_spec.offset,
        distinct=final_spec.distinct,
        ctes=contract_ctes,
        assumptions=[*final_spec.assumptions, f"CTE plan: {outline.reasoning}"],
        ambiguities=final_spec.ambiguities,
        intent_summary=final_spec.intent_summary or outline.final_purpose,
    )

    if not _validate_cte_accord(accord, schema_graph):
        return None

    return accord


# --- Stage 3: Assembly ---

def assemble_cte_query(
    cte_specs: List[Tuple[str, "Spec"]],
    final_spec: "Spec",
    dialect: str = "sqlite",
) -> str:
    """Assemble CTEs and final query into SQL."""
    parts = []
    
    # WITH clause
    if cte_specs:
        cte_parts = []
        for name, spec in cte_specs:
            cte_sql = _spec_to_sql(spec)
            cte_parts.append(f"{name} AS (\n{cte_sql}\n)")
        parts.append("WITH " + ",\n".join(cte_parts))
    
    # Main query
    parts.append(_spec_to_sql(final_spec))
    
    return "\n".join(parts)


def _spec_to_sql(spec: "Spec") -> str:
    """Convert Spec to SQL string."""
    parts = []
    
    # SELECT
    if not spec.select:
        select_str = "*"
    else:
        select_exprs = []
        for s in spec.select:
            if s.aggregation:
                expr = f"{s.aggregation}({s.column})"
            else:
                expr = s.column
            if s.alias:
                expr += f" AS {s.alias}"
            select_exprs.append(expr)
        select_str = ", ".join(select_exprs)
    
    if spec.distinct:
        parts.append(f"SELECT DISTINCT {select_str}")
    else:
        parts.append(f"SELECT {select_str}")
    
    # FROM
    if spec.from_tables:
        parts.append(f"FROM {', '.join(spec.from_tables)}")
    
    # JOINs
    for join in spec.joins:
        join_clause = f"{join.join_type} JOIN {join.table}"
        if join.on_left and join.on_right:
            join_clause += f" ON {join.on_left} = {join.on_right}"
        parts.append(join_clause)
    
    # WHERE
    if spec.where:
        where_parts = []
        for f in spec.where:
            if f.op.upper() in ("IS NULL", "IS NOT NULL"):
                where_parts.append(f"{f.column} {f.op}")
            elif f.op.upper() == "IN":
                where_parts.append(f"{f.column} IN ({f.value})")
            elif f.op.upper() == "LIKE":
                where_parts.append(f"{f.column} LIKE '{f.value}'")
            else:
                # Quote strings, leave numbers as-is
                val = f.value
                if f.value_type == "literal" and not _is_numeric(val):
                    val = f"'{val}'"
                where_parts.append(f"{f.column} {f.op} {val}")
        parts.append(f"WHERE {' AND '.join(where_parts)}")
    
    # GROUP BY
    if spec.group_by:
        parts.append(f"GROUP BY {', '.join(spec.group_by)}")
    
    # HAVING
    if spec.having:
        having_parts = []
        for f in spec.having:
            val = f.value
            if f.value_type == "literal" and not _is_numeric(val):
                val = f"'{val}'"
            having_parts.append(f"{f.column} {f.op} {val}")
        parts.append(f"HAVING {' AND '.join(having_parts)}")
    
    # ORDER BY
    if spec.order_by:
        order_parts = [f"{o.column} {o.direction}" for o in spec.order_by]
        parts.append(f"ORDER BY {', '.join(order_parts)}")
    
    # LIMIT
    if spec.limit is not None:
        parts.append(f"LIMIT {spec.limit}")
    
    return "\n".join(parts)


def _is_numeric(value: str) -> bool:
    """Check if value looks numeric."""
    try:
        float(value)
        return True
    except (ValueError, TypeError):
        return False


def _validate_sql_syntax(sql: str, dialect: str = "sqlite") -> Tuple[bool, str]:
    """Validate SQL syntax with basic checks.
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check balanced parentheses
    if sql.count("(") != sql.count(")"):
        return False, "Unbalanced parentheses"
    
    # Check for common syntax errors
    import re
    
    # Check for empty SELECT
    if re.search(r'SELECT\s*FROM', sql, re.IGNORECASE):
        return False, "Empty SELECT clause"
    
    # Check for trailing comma before FROM
    if re.search(r',\s*FROM', sql, re.IGNORECASE):
        return False, "Trailing comma before FROM"
    
    # Check for double commas
    if ',,' in sql:
        return False, "Double comma"
    
    # Check for missing FROM
    if 'SELECT' in sql.upper() and 'FROM' not in sql.upper():
        # Might be scalar select, which is OK
        pass
    
    return True, ""


def _cte_has_invalid_refs(sql: str, schema_graph: Optional["SchemaGraph"]) -> bool:
    import re

    def _split_top_level(expr: str) -> List[str]:
        parts: List[str] = []
        depth = 0
        current: List[str] = []
        for ch in expr:
            if ch == "," and depth == 0:
                part = "".join(current).strip()
                if part:
                    parts.append(part)
                current = []
                continue
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            current.append(ch)
        tail = "".join(current).strip()
        if tail:
            parts.append(tail)
        return parts

    def _extract_select_aliases(block_sql: str) -> set[str]:
        match = re.search(r"\bSELECT\b(.*?)\bFROM\b", block_sql, flags=re.IGNORECASE | re.DOTALL)
        if not match:
            return set()
        select_part = match.group(1)
        aliases: set[str] = set()
        for expr in _split_top_level(select_part):
            alias_match = re.search(r"\bAS\s+([A-Za-z_][A-Za-z0-9_]*)\b", expr, flags=re.IGNORECASE)
            if alias_match:
                aliases.add(alias_match.group(1).lower())
                continue
            tokens = re.split(r"\s+", expr.strip())
            if len(tokens) >= 2:
                aliases.add(tokens[-1].strip('"').lower())
                continue
            col_match = re.match(r"\b\w+\.(\w+)\b", expr.strip())
            if col_match:
                aliases.add(col_match.group(1).lower())
        return aliases

    def _extract_cte_blocks(sql_text: str) -> Tuple[List[Tuple[str, str]], str]:
        match = re.search(r"\bWITH\b", sql_text, flags=re.IGNORECASE)
        if not match:
            return [], sql_text
        idx = match.end()
        recursive_match = re.match(r"\s*RECURSIVE\b", sql_text[idx:], flags=re.IGNORECASE)
        if recursive_match:
            idx += recursive_match.end()
        blocks: List[Tuple[str, str]] = []
        length = len(sql_text)
        while idx < length:
            while idx < length and (sql_text[idx].isspace() or sql_text[idx] == ","):
                idx += 1
            name_match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", sql_text[idx:])
            if not name_match:
                break
            name = name_match.group(1)
            idx += name_match.end()
            as_match = re.match(r"\s*AS\s*\(", sql_text[idx:], flags=re.IGNORECASE)
            if not as_match:
                break
            idx += as_match.end()
            start = idx
            depth = 1
            while idx < length and depth > 0:
                if sql_text[idx] == "(":
                    depth += 1
                elif sql_text[idx] == ")":
                    depth -= 1
                idx += 1
            body = sql_text[start:idx - 1]
            blocks.append((name, body))
            while idx < length and sql_text[idx].isspace():
                idx += 1
            if idx < length and sql_text[idx] == ",":
                idx += 1
                continue
            break
        return blocks, sql_text[idx:]

    cte_blocks, final_sql = _extract_cte_blocks(sql)
    cte_names = {name.lower() for name, _ in cte_blocks}
    cte_outputs: Dict[str, set[str]] = {}
    for name, body in cte_blocks:
        cols = _extract_select_aliases(body)
        if cols:
            cte_outputs[name.lower()] = cols

    base_tables = set(schema_graph.tables.keys()) if schema_graph else set()
    alias_map: Dict[str, str] = {}
    sql_keywords = {
        "join",
        "inner",
        "left",
        "right",
        "full",
        "cross",
        "on",
        "where",
        "group",
        "order",
        "limit",
        "union",
        "select",
    }

    def _scope_has_invalid_refs(scope_sql: str, available_ctes: set[str]) -> bool:
        alias_map.clear()
        for match in re.finditer(
            r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*)?",
            scope_sql,
            flags=re.IGNORECASE,
        ):
            table = match.group(1)
            alias = match.group(2)
            if alias and alias.lower() in sql_keywords:
                alias = None
            key = (alias or table).lower()
            alias_map[key] = table.lower()

        valid_qualifiers = set(alias_map.keys()) | base_tables | available_ctes

        refs = re.findall(r"\b(\w+)\.([A-Za-z_][A-Za-z0-9_]*)\b", scope_sql)
        quoted_refs = re.findall(r"\b(\w+)\.\"([^\"]+)\"", scope_sql)
        for table_name, col_name in refs + quoted_refs:
            qualifier = table_name.lower()
            if qualifier not in valid_qualifiers:
                return True
            resolved_table = alias_map.get(qualifier, qualifier)
            if resolved_table in available_ctes:
                allowed = cte_outputs.get(resolved_table)
                if allowed and col_name.lower() not in allowed:
                    return True
                continue
            if schema_graph and resolved_table in base_tables:
                if schema_graph.get_column(resolved_table, col_name) is None:
                    return True
        return False

    available_ctes: set[str] = set()
    for name, body in cte_blocks:
        if _scope_has_invalid_refs(body, available_ctes):
            return True
        available_ctes.add(name.lower())

    if final_sql and _scope_has_invalid_refs(final_sql, cte_names):
        return True

    return False


def _fix_common_sql_issues(sql: str, dialect: str = "") -> str:
    """Fix common SQL generation issues."""
    import re
    
    # Fix double parentheses like ((expr))
    sql = re.sub(r'\(\(([^()]+)\)\)', r'(\1)', sql)
    
    # Fix null(...) which should just be the column
    sql = re.sub(r'\bnull\(([^)]+)\)', r'\1', sql, flags=re.IGNORECASE)
    
    # Fix trailing commas before FROM
    sql = re.sub(r',\s*\n\s*FROM', '\nFROM', sql)
    
    # Fix empty SELECT (just *)
    sql = re.sub(r'SELECT\s+,', 'SELECT', sql)

    # Fix doubled single-quoted literals like ''delivered''
    sql = re.sub(r"''([A-Za-z0-9_]+)''", r"'\1'", sql)

    # Remove empty filter predicates
    sql = re.sub(r"\bWHERE\s*=\s*''", "WHERE 1=1", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\bWHERE\s*=\s*\"\"", "WHERE 1=1", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\bAND\s*=\s*''", "", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\bAND\s*=\s*\"\"", "", sql, flags=re.IGNORECASE)

    # Merge consecutive duplicate joins to the same CTE/table (avoid ambiguous columns)
    sql = re.sub(
        r"(\b(?:INNER\s+)?JOIN\s+(?P<table>\w+)\s+ON\s+[^\n]+)\n\s*(?:INNER\s+)?JOIN\s+(?P=table)\s+ON\s+([^\n]+)",
        r"\1 AND \3",
        sql,
        flags=re.IGNORECASE,
    )

    if dialect.lower() == "sqlite":
        sql = _normalize_sqlite_cte_sql(sql)

    return sql


def _normalize_sqlite_cte_sql(sql: str) -> str:
    """Normalize SQLite-specific syntax for CTE output."""
    import re

    # Replace STRING_AGG with group_concat
    sql = re.sub(r"\bSTRING_AGG\s*\(", "group_concat(", sql, flags=re.IGNORECASE)

    # Replace EXTRACT for common parts
    extract_map = {
        "YEAR": "%Y",
        "MONTH": "%m",
        "DAY": "%d",
    }
    for part, fmt in extract_map.items():
        sql = re.sub(
            rf"\bEXTRACT\s*\(\s*{part}\s+FROM\s+([^\)]+)\)",
            rf"strftime('{fmt}', \1)",
            sql,
            flags=re.IGNORECASE,
        )

    # Quote identifiers with special characters after table alias
    def _quote_match(match: re.Match) -> str:
        table = match.group("table")
        col = match.group("col")
        if all(ch.isalnum() or ch == "_" for ch in col):
            return match.group(0)
        return f"{table}.\"{col}\""

    sql = re.sub(
        r"(?P<table>\b\w+)\.(?P<col>[A-Za-z0-9_%/\-]+)",
        _quote_match,
        sql,
    )

    return sql


# --- Main Entry Point ---

def generate_with_ctes(
    task: "Task",
    schema_text: str,
    llm: "LLMClient",
    external_knowledge: Optional[str] = None,
    schema_graph: Optional["SchemaGraph"] = None,
    force_multi_stage: bool = False,
) -> Tuple[Optional[str], QueryOutline]:
    """Main entry point - generate SQL with CTEs if needed.
    
    Returns:
        Tuple of (sql_string, outline)
    """
    # Workload-agnostic path only: no hardcoded question/schema overrides.
    # Stage 1: Check if CTEs are needed
    outline = plan_query_outline(
        task.question,
        schema_text,
        llm,
        external_knowledge=external_knowledge,
    )
    
    logger.info(
        "CTE planner: needs_ctes=%s, num_ctes=%d, reasoning=%s",
        outline.needs_ctes,
        len(outline.ctes),
        outline.reasoning[:100] if outline.reasoning else "",
    )
    
    if not outline.needs_ctes:
        # Return None to signal caller should use standard path
        return None, outline
    
    # NEW: Try direct single-shot generation first (keeps full context)
    sql = None
    if force_multi_stage:
        logger.info("Skipping direct CTE generation (force_multi_stage)")
    else:
        logger.info("Trying direct CTE generation with full context...")
        sql = generate_cte_sql_direct(
            task.question,
            schema_text,
            llm,
            external_knowledge=external_knowledge,
            dialect=task.dialect,
            schema_graph=schema_graph,
        )
    
    if sql:
        # Fix common issues
        sql = _fix_common_sql_issues(sql, task.dialect)
        
        # Validate syntax
        is_valid, error = _validate_sql_syntax(sql, task.dialect)
        if is_valid:
            if _cte_has_invalid_refs(sql, schema_graph):
                logger.warning("Direct CTE SQL has invalid references, falling back to multi-stage")
            else:
                logger.info("Direct CTE generation succeeded:\n%s", sql[:1000])
                return sql, outline
        else:
            logger.warning("Direct CTE SQL has syntax error: %s, falling back to multi-stage", error)
    
    # Fallback: Multi-stage approach (original)
    logger.info("Falling back to multi-stage CTE generation...")
    
    # Stage 2: Generate specs for each CTE
    cte_specs: Dict[str, "Spec"] = {}
    for cte in outline.ctes:
        logger.info("Generating CTE: %s - %s", cte.name, cte.purpose[:50])
        try:
            spec = build_cte_spec(cte, schema_text, cte_specs, llm)
        except Exception as exc:
            logger.warning("CTE spec generation failed for %s: %s", cte.name, exc)
            spec = _fallback_cte_spec(cte)
        cte_specs[cte.name] = spec
    
    # Stage 3: Generate final query spec
    try:
        final_spec = build_final_spec(outline, cte_specs, task.question, llm)
    except Exception as exc:
        logger.warning("Final spec generation failed: %s", exc)
        last_cte = list(cte_specs.keys())[-1] if cte_specs else "result"
        from .contracts import Spec, SelectExpr
        final_spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=[last_cte],
            intent_summary=outline.final_purpose,
        )
    logger.debug("Final spec: from_tables=%s, select=%d items", 
                 final_spec.from_tables, len(final_spec.select))
    
    # Stage 4: Assemble and validate
    sql = assemble_cte_query(
        list(cte_specs.items()),
        final_spec,
        dialect=task.dialect,
    )
    
    # Fix common issues
    sql = _fix_common_sql_issues(sql, task.dialect)
    
    # Validate syntax
    is_valid, error = _validate_sql_syntax(sql, task.dialect)
    if not is_valid:
        logger.warning("CTE SQL has syntax error: %s", error)
        logger.debug("Problematic SQL:\n%s", sql)
    elif _cte_has_invalid_refs(sql, schema_graph):
        if task.dialect.lower() == "sqlite":
            logger.warning("CTE SQL has invalid references; proceeding for sqlite")
        else:
            logger.warning("CTE SQL has invalid references, falling back to standard path")
            return None, outline
    
    logger.info("Generated CTE query:\n%s", sql[:1000])
    
    return sql, outline


def rescue_pattern_sql(task: "Task", schema_graph: Optional["SchemaGraph"]) -> Tuple[Optional[str], Optional[str]]:
    del task, schema_graph
    return None, None
