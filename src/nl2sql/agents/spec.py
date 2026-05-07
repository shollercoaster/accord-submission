from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

from ..contracts import (
    Ambiguity,
    Evidence,
    FilterSpec,
    JoinSpec,
    OrderSpec,
    PivotSpec,
    SelectExpr,
    Spec,
    Task,
)
from ..llm import LLMClient
from ..schema_types import SchemaGraph
from ..spec_validator import SpecValidationResult, validate_spec as validate_spec_with_schema
from .grain_repair import auto_repair_spec

if TYPE_CHECKING:
    from ..model_registry import ModelRegistry

logger = logging.getLogger("nl2sql")


class GroundingError(Exception):
    """Raised when the grounding provided wrong/insufficient tables."""
    def __init__(self, message: str, bad_tables: List[str]):
        super().__init__(message)
        self.bad_tables = bad_tables


class SpecAlignmentError(Exception):
    """Raised when the spec/accord builder cannot align with the schema after retries.

    The orchestrator should treat this as a signal to route the task to a
    direct-generation fallback (LLM with full schema text + question), rather
    than emitting a heuristic SELECT * placeholder into the candidate pool.
    """
    def __init__(self, message: str, attempts: int, last_error: Optional[str] = None):
        super().__init__(message)
        self.attempts = attempts
        self.last_error = last_error

_SPEC_PROMPT = """\
You are SpecGen. Convert the user's natural language question into a structured SQL query specification.

CRITICAL: You MUST use ONLY the exact table and column names from the schema below.
Do NOT invent or assume table/column names. If a table or column doesn't exist in the schema, it cannot be used.

DATABASE SCHEMA (use ONLY these tables and columns):
{schema_detail}

Your output must be a JSON object with this schema:
{{
  "intent_summary": "Brief description of what the query should return",
  "select": [
    {{
      "column": "table.column (MUST exist in schema above)",
      "aggregation": "COUNT|SUM|AVG|MIN|MAX|COUNT_DISTINCT or null",
      "alias": "output column name or null",
      "distinct": false
    }}
  ],
  "from_tables": ["table name from schema"],
  "joins": [
    {{
      "table": "table to join",
      "join_type": "INNER|LEFT|RIGHT",
      "on_left": "left_table.column",
      "on_right": "right_table.column"
    }}
  ],
  "where": [
    {{
      "column": "table.column",
      "op": "=|!=|>|<|>=|<=|LIKE|IN|IS NULL|IS NOT NULL|BETWEEN",
      "value": "the filter value",
      "value_type": "literal|column|subquery"
    }}
  ],
  "group_by": ["columns to group by"],
  "having": [{{"column": "...", "op": "...", "value": "..."}}],
  "order_by": [
    {{
      "column": "table.column or alias",
      "direction": "ASC|DESC"
    }}
  ],
  "limit": null or integer,
  "distinct": false,
  "assumptions": ["any assumptions made to resolve ambiguity"],
  "ambiguities": [{{"issue": "...", "resolution": "..."}}]
}}

IMPORTANT RULES:

Schema rules:
1. Use ONLY tables and columns that exist in the schema above
2. Use table.column format to avoid ambiguity
3. Select tables based on entities and relationships implied by the question and foreign keys in schema

Column selection rules:
4. When question asks for "name", "title", or other display values → use Name/Title columns, NOT ID columns
5. ID columns (*_id, *_ID) are for joins only, not for display in SELECT unless specifically asked
6. Prefer human-readable columns (Name, Title, Description) over technical columns (ID, Code)

Aggregation rules:
7. "average/sum/total OF <column>" or "average/sum/total <column>" → compute aggregation: AVG(column), SUM(column)
8. "THE average" / "THE total" (definite article, no column specified) → check if a pre-computed column exists with that name
9. "how many", "count", "number of" → COUNT(*)
10. "highest", "maximum", "most" → MAX() or ORDER BY DESC LIMIT 1
11. "lowest", "minimum", "least" → MIN() or ORDER BY ASC LIMIT 1

Filter value rules:
12. For categorical columns, use value formats that match the column and available evidence
13. Match filter values to the column's data type - strings for text, numbers for numeric columns
13a. When a column shows [samples: ...], your filter literals MUST follow the same
     format as those samples. Example: if samples show '201308', '201312' (YYYYMM
     strings), filter with `Date = '201308'` or `SUBSTR(Date, 1, 4) = '2013'`,
     NEVER with ISO date('2013-08-01') / strftime('%Y', Date) / BETWEEN
     date('2013-08-01') AND date('2013-11-30').

Exclusion/negation patterns:
14. "X that do NOT have Y" or "X without Y" → use NOT IN subquery or NOT EXISTS:
    WHERE x.id NOT IN (SELECT x_id FROM junction WHERE condition)
15. "X except those with Y" → similar NOT IN pattern
16. Prefer exclusion patterns that preserve correctness across NULL semantics (NOT EXISTS is often safest)

DISTINCT rules:
17. Add DISTINCT only when required by question intent or join multiplicity
18. Do NOT add DISTINCT for simple 1:1 or 1:N joins (most FK relationships)
19. When in doubt, do NOT add DISTINCT - duplicates in output are often expected

SELECT targeting rules:
20. "What is the X" or "Which X has..." → X should appear in SELECT
21. Don't join to unrelated tables just because they exist - only join if columns are needed

Question: {question}
{history}
{knowledge}
{repair_feedback}
{dialect_guidance}
Return JSON only, no markdown.
"""


def _parse_select_expr(item: dict) -> SelectExpr:
    return SelectExpr(
        column=str(item.get("column", "*")),
        aggregation=item.get("aggregation"),
        alias=item.get("alias"),
        distinct=bool(item.get("distinct", False)),
    )


def _parse_join_spec(item: dict) -> JoinSpec:
    return JoinSpec(
        table=str(item.get("table", "")),
        join_type=str(item.get("join_type", "INNER")).upper(),
        on_left=str(item.get("on_left", "")),
        on_right=str(item.get("on_right", "")),
    )


def _parse_filter_spec(item: dict) -> FilterSpec:
    return FilterSpec(
        column=str(item.get("column", "")),
        op=str(item.get("op", "=")),
        value=str(item.get("value", "")),
        value_type=str(item.get("value_type", "literal")),
    )


def _parse_order_spec(item: dict) -> OrderSpec:
    return OrderSpec(
        column=str(item.get("column", "")),
        direction=str(item.get("direction", "ASC")).upper(),
        nulls=item.get("nulls"),
    )


def _parse_ambiguity(item) -> Ambiguity:
    if isinstance(item, dict):
        return Ambiguity(
            issue=str(item.get("issue", "")),
            resolution=str(item.get("resolution", item.get("preferred_resolution", ""))),
        )
    return Ambiguity(issue=str(item))


def _spec_from_json(payload: dict) -> Spec:
    select = [_parse_select_expr(item) for item in payload.get("select", [])]
    joins = [_parse_join_spec(item) for item in payload.get("joins", [])]
    where = [_parse_filter_spec(item) for item in payload.get("where", [])]
    having = [_parse_filter_spec(item) for item in payload.get("having", [])]
    order_by = [_parse_order_spec(item) for item in payload.get("order_by", [])]
    ambiguities = [_parse_ambiguity(item) for item in payload.get("ambiguities", [])]
    
    limit_value = payload.get("limit")
    if isinstance(limit_value, str) and limit_value.isdigit():
        limit_value = int(limit_value)
    elif not isinstance(limit_value, int):
        limit_value = None

    offset_value = payload.get("offset")
    if isinstance(offset_value, str) and offset_value.isdigit():
        offset_value = int(offset_value)
    elif not isinstance(offset_value, int):
        offset_value = None

    pivot_spec = None
    pivot_payload = payload.get("pivot")
    if isinstance(pivot_payload, dict):
        raw_values = pivot_payload.get("pivot_values", [])
        if not isinstance(raw_values, list):
            raw_values = []
        pivot_spec = PivotSpec(
            value_column=str(pivot_payload.get("value_column", "")),
            pivot_column=str(pivot_payload.get("pivot_column", "")),
            pivot_values=[str(v) for v in raw_values],
            agg_function=str(pivot_payload.get("agg_function", "SUM")),
        )
    
    return Spec(
        select=select,
        from_tables=[str(t) for t in payload.get("from_tables", [])],
        joins=joins,
        where=where,
        group_by=[str(g) for g in payload.get("group_by", [])],
        having=having,
        order_by=order_by,
        limit=limit_value,
        offset=offset_value,
        distinct=bool(payload.get("distinct", False)),
        pivot=pivot_spec,
        assumptions=[str(a) for a in payload.get("assumptions", [])],
        ambiguities=ambiguities,
        intent_summary=str(payload.get("intent_summary", "")),
    )


def _heuristic_spec(task: Task, evidence: Evidence) -> Spec:
    """Fallback heuristic when LLM is unavailable."""
    question = task.question.lower()
    
    # Detect aggregation
    select: list[SelectExpr] = []
    if any(word in question for word in ["count", "how many", "number of"]):
        select = [SelectExpr(column="*", aggregation="COUNT", alias="count")]
    elif "average" in question or "avg" in question or "mean" in question:
        # Try to find a numeric column
        for col in evidence.columns:
            col_name = col.split(".")[-1].lower()
            if col_name in ["age", "salary", "price", "amount", "value", "score", "rating"]:
                select = [SelectExpr(column=col, aggregation="AVG", alias=f"avg_{col_name}")]
                break
    elif "total" in question or "sum" in question:
        for col in evidence.columns:
            col_name = col.split(".")[-1].lower()
            if col_name in ["amount", "price", "value", "quantity", "cost", "salary"]:
                select = [SelectExpr(column=col, aggregation="SUM", alias=f"total_{col_name}")]
                break
    
    # Detect ordering. Only emit ORDER BY when we can point at a real column
    # from evidence — otherwise we generate phantom references like
    # ``ORDER BY value`` that pollute the downstream candidate pool.
    order_by: list[OrderSpec] = []
    limit = None
    superlative_columns = {"value", "amount", "price", "score", "rating", "salary", "age", "quantity"}

    def _pick_numeric_column() -> Optional[str]:
        for col in evidence.columns:
            if col.split(".")[-1].lower() in superlative_columns:
                return col
        return None

    if any(word in question for word in ["highest", "most", "top", "maximum", "max", "largest", "greatest"]):
        ordering_col = _pick_numeric_column()
        if ordering_col is not None:
            order_by = [OrderSpec(column=ordering_col, direction="DESC")]
            limit = 1
    elif any(word in question for word in ["lowest", "least", "minimum", "min", "smallest", "fewest"]):
        ordering_col = _pick_numeric_column()
        if ordering_col is not None:
            order_by = [OrderSpec(column=ordering_col, direction="ASC")]
            limit = 1
    
    # Extract limit from question
    limit_match = re.search(r"\b(top|first|last)\s+(\d+)\b", task.question, re.IGNORECASE)
    if limit_match:
        limit = int(limit_match.group(2))
    
    # Default select if none detected
    if not select:
        # Try to find identifier columns
        for col in evidence.columns:
            col_name = col.split(".")[-1].lower()
            if col_name in ["name", "title", "label", "id"]:
                select = [SelectExpr(column=col)]
                break
        if not select and evidence.columns:
            select = [SelectExpr(column=evidence.columns[0])]
    
    return Spec(
        select=select,
        from_tables=evidence.tables[:1] if evidence.tables else [],
        order_by=order_by,
        limit=limit,
        intent_summary=f"Heuristic interpretation of: {task.question}",
    )


def _get_column_hint(col_name: str, col, table) -> str:
    """Get a hint for column usage (display vs reference)."""
    name_lower = col_name.lower()
    
    # ID columns are for joins/references
    if name_lower.endswith('_id') or name_lower == 'id':
        if col_name in table.primary_key:
            return " [PK - use for joins]"
        return " [FK - use for joins, not display]"
    
    # Display-friendly columns
    if name_lower in ('name', 'title', 'label', 'description', 'fname', 'lname', 
                      'first_name', 'last_name', 'song_name', 'concert_name'):
        return " [display - use in SELECT]"
    
    # Aggregatable numeric columns
    if col.sql_type and col.sql_type.name in ('INTEGER', 'REAL', 'NUMERIC', 'FLOAT', 'DECIMAL'):
        if name_lower in ('age', 'salary', 'price', 'amount', 'quantity', 'weight', 
                          'capacity', 'score', 'rating', 'average'):
            return " [numeric - can aggregate]"
    
    return ""


def _format_sample_values(samples: List[str], limit: int = 5) -> str:
    """Format a small list of sampled values for inclusion in the prompt."""
    if not samples:
        return ""
    rendered: List[str] = []
    for raw in samples[:limit]:
        text = str(raw)
        # Render bare numerics unquoted; everything else gets quoted so the
        # LLM can see the literal format (e.g., '201308' for YYYYMM strings).
        if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
            rendered.append(text)
        else:
            escaped = text.replace("'", "''")
            rendered.append(f"'{escaped}'")
    return ", ".join(rendered)


def _build_schema_detail(schema: SchemaGraph, evidence: Evidence) -> str:
    """Build detailed schema string for prompt."""
    lines = []

    # Include tables from evidence, or all if no evidence
    tables_to_show = evidence.tables if evidence.tables else list(schema.tables.keys())

    column_samples = evidence.column_samples or {}
    samples_lookup = {key.lower(): vals for key, vals in column_samples.items()}

    for table_name in tables_to_show:
        table = schema.get_table(table_name)
        if table is None:
            # Try case-insensitive lookup
            for schema_table_name in schema.tables:
                if schema_table_name.lower() == table_name.lower():
                    table = schema.get_table(schema_table_name)
                    break
        if table is None:
            logger.warning("Table '%s' from evidence not found in schema. Available: %s",
                          table_name, list(schema.tables.keys()))
            continue

        # Table header with primary key
        pk_str = f" (PK: {', '.join(table.primary_key)})" if table.primary_key else ""
        lines.append(f"\n{table.name}{pk_str}:")

        # List all columns with types and hints
        for col_name, col in table.columns.items():
            type_str = col.sql_type.name if col.sql_type else "UNKNOWN"
            nullable = "" if col.nullable else " NOT NULL"
            hint = _get_column_hint(col_name, col, table)
            samples = samples_lookup.get(f"{table.name}.{col_name}".lower(), [])
            sample_str = _format_sample_values(samples)
            sample_hint = f" [samples: {sample_str}]" if sample_str else ""
            lines.append(f"  - {col_name}: {type_str}{nullable}{hint}{sample_hint}")
    
    # Show foreign key relationships with explicit JOIN guidance
    if schema.foreign_keys:
        lines.append("\nForeign Keys (use these for JOINs):")
        for fk in schema.foreign_keys:
            if fk.from_table.lower() in [t.lower() for t in tables_to_show]:
                # Make join condition explicit
                from_cols = fk.from_columns if hasattr(fk, 'from_columns') else [fk.from_column]
                to_cols = fk.to_columns if hasattr(fk, 'to_columns') else [fk.to_column]
                join_cond = " AND ".join(f"{fk.from_table}.{fc} = {fk.to_table}.{tc}" 
                                        for fc, tc in zip(from_cols, to_cols))
                lines.append(f"  - JOIN ON: {join_cond}")
    
    return "\n".join(lines)


def _check_spec_against_evidence(spec: Spec, evidence: Evidence) -> Optional[str]:
    """Check if the spec uses tables that grounding identified.
    
    If grounding found 'singer' but spec uses 'stadium', that's a clear mismatch.
    Returns error message if TABLE mismatch, None if OK.
    
    Note: Column mismatches are just logged as warnings, not errors.
    The LLM might legitimately use a subset or related columns.
    """
    if not evidence.tables:
        return None  # No evidence to compare against
    
    # Get tables used in spec
    spec_tables = set(t.lower() for t in spec.from_tables)
    for j in spec.joins:
        spec_tables.add(j.table.lower())
    
    evidence_tables = set(t.lower() for t in evidence.tables)
    
    # Check if spec uses ANY of the grounded tables
    # This is the strong signal - using completely different tables is suspicious
    overlap = spec_tables & evidence_tables
    if not overlap and spec_tables:
        return (f"You used tables ({', '.join(sorted(spec_tables))}) but these are NOT relevant. "
                f"The correct tables for this question are: {sorted(evidence_tables)}. "
                "Start with these tables; only add directly related tables when required for joins or filters.")
    
    # Column check is just a warning, not an error
    # The LLM might use related columns, aggregations, or a subset
    if evidence.columns:
        evidence_cols = set(c.lower().split('.')[-1] for c in evidence.columns)
        spec_cols = set()
        for s in spec.select:
            if s.column:
                spec_cols.add(s.column.lower().split('.')[-1])
        for f in spec.where:
            spec_cols.add(f.column.lower().split('.')[-1])
        
        col_overlap = spec_cols & evidence_cols
        if not col_overlap and spec_cols and len(evidence_cols) > 2:
            # Just log, don't return error
            logger.debug(
                "Spec columns (%s) don't overlap with evidence (%s) - might be OK",
                spec_cols, list(evidence_cols)[:5]
            )
    
    return None


def _fix_id_vs_name_columns(spec: Spec, question: str, schema: Optional[SchemaGraph]) -> Spec:
    """Fix cases where ID column is selected instead of Name column.
    
    When question asks for "name" but spec selects an ID column,
    and a Name column exists in the same table, swap them.
    """
    if not schema:
        return spec
    
    question_lower = question.lower()
    
    # Check if question asks for name/title
    asks_for_name = any(word in question_lower for word in ['name', 'title', 'called'])
    if not asks_for_name:
        return spec
    
    # Check each selected column
    new_select = []
    changed = False
    
    for sel in spec.select:
        col_name = sel.column
        col_lower = col_name.lower().split('.')[-1] if '.' in col_name else col_name.lower()
        
        # If selecting an ID column
        if col_lower.endswith('_id') or col_lower == 'id':
            # Find the table
            table_name = col_name.split('.')[0] if '.' in col_name else None
            if not table_name:
                # Try to find from from_tables
                for t in spec.from_tables:
                    table = schema.get_table(t)
                    if table and col_lower in [c.lower() for c in table.columns]:
                        table_name = t
                        break
            
            if table_name:
                table = schema.get_table(table_name)
                if table:
                    # Look for a Name column in the same table
                    name_col = None
                    for c in table.columns:
                        c_lower = c.lower()
                        if c_lower in ('name', 'title', 'fname', 'lname', 'song_name', 
                                       'concert_name', 'first_name', 'last_name'):
                            name_col = c
                            break
                    
                    if name_col:
                        logger.info("auto-fix: swapping %s → %s.%s (question asks for name)", 
                                   col_name, table_name, name_col)
                        new_select.append(SelectExpr(
                            column=f"{table_name}.{name_col}",
                            aggregation=sel.aggregation,
                            alias=sel.alias,
                            distinct=sel.distinct,
                        ))
                        changed = True
                        continue
        
        new_select.append(sel)
    
    if changed:
        return Spec(
            select=new_select,
            from_tables=spec.from_tables,
            joins=spec.joins,
            where=spec.where,
            group_by=spec.group_by,
            having=spec.having,
            order_by=spec.order_by,
            limit=spec.limit,
            distinct=spec.distinct,
            assumptions=spec.assumptions + ["Auto-fixed: ID column → Name column"],
            ambiguities=spec.ambiguities,
            intent_summary=spec.intent_summary,
        )
    
    return spec


_FULL_NAME_COLUMN_PAIRS = [
    ("first_name", "last_name"),
    ("firstname", "lastname"),
    ("fname", "lname"),
    ("forename", "surname"),
    ("given_name", "family_name"),
]


def _build_full_name_expr(table_name: str, table) -> Optional[str]:
    columns_by_lower = {c.lower(): c for c in table.columns}
    for first_lower, last_lower in _FULL_NAME_COLUMN_PAIRS:
        if first_lower in columns_by_lower and last_lower in columns_by_lower:
            first_col = columns_by_lower[first_lower]
            last_col = columns_by_lower[last_lower]
            return f"{table_name}.{first_col} || ' ' || {table_name}.{last_col}"
    return None


def _select_has_full_name(select: List[SelectExpr]) -> bool:
    for sel in select:
        if not sel.column:
            continue
        col_lower = sel.column.lower()
        if sel.alias and "full" in sel.alias.lower():
            return True
        if "||" in col_lower and any(
            first in col_lower for first, _ in _FULL_NAME_COLUMN_PAIRS
        ) and any(
            last in col_lower for _, last in _FULL_NAME_COLUMN_PAIRS
        ):
            return True
    return False


def _fix_full_name_columns(spec: Spec, question: str, schema: Optional[SchemaGraph]) -> Spec:
    """Swap name/id columns for full-name expressions when asked.
    
    If a table has first/last name columns and the question asks for full name,
    replace a selected ID/name column with a concatenated full name expression.
    """
    if not schema:
        return spec
    
    question_lower = question.lower()
    if "full name" not in question_lower and "full names" not in question_lower:
        return spec
    
    if _select_has_full_name(spec.select):
        return spec
    
    table_names = set(spec.from_tables)
    table_names.update(j.table for j in spec.joins)
    
    full_name_exprs = {}
    for table_name in table_names:
        table = schema.get_table(table_name)
        if not table:
            continue
        expr = _build_full_name_expr(table_name, table)
        if expr:
            full_name_exprs[table_name] = expr
    
    if not full_name_exprs:
        return spec
    
    new_select: List[SelectExpr] = []
    new_group_by = list(spec.group_by)
    new_order_by = list(spec.order_by)
    changed = False
    replaced_tables = set()
    
    for sel in spec.select:
        col = sel.column
        if not col or "(" in col or "||" in col:
            new_select.append(sel)
            continue
        
        selected_table_name = col.split(".")[0] if "." in col else None
        if not selected_table_name or selected_table_name not in full_name_exprs or selected_table_name in replaced_tables:
            new_select.append(sel)
            continue
        
        col_name = col.split(".")[-1].lower()
        is_nameish = col_name.endswith("_id") or col_name == "id" or col_name in (
            "name",
            "first_name",
            "last_name",
            "firstname",
            "lastname",
            "forename",
            "surname",
            "fname",
            "lname",
        )
        if not is_nameish:
            new_select.append(sel)
            continue
        
        expr = full_name_exprs[selected_table_name]
        alias = sel.alias or f"{selected_table_name}_full_name"
        new_select.append(SelectExpr(
            column=expr,
            aggregation=sel.aggregation,
            alias=alias,
            distinct=sel.distinct,
        ))
        new_group_by = [expr if g == col else g for g in new_group_by]
        updated_order_by = []
        for order in new_order_by:
            if order.column == col:
                updated_order_by.append(OrderSpec(column=alias, direction=order.direction, nulls=order.nulls))
            else:
                updated_order_by.append(order)
        new_order_by = updated_order_by
        changed = True
        replaced_tables.add(selected_table_name)
    
    if not changed:
        return spec
    
    return Spec(
        select=new_select,
        from_tables=spec.from_tables,
        joins=spec.joins,
        where=spec.where,
        group_by=new_group_by,
        having=spec.having,
        order_by=new_order_by,
        limit=spec.limit,
        distinct=spec.distinct,
        assumptions=spec.assumptions + ["Auto-fixed: full name concatenation"],
        ambiguities=spec.ambiguities,
        intent_summary=spec.intent_summary,
    )


def _fix_precomputed_column_vs_aggregation(spec: Spec, question: str, schema: Optional[SchemaGraph]) -> Spec:
    """Fix cases where AVG/SUM is used but a pre-computed column exists.
    
    Pattern: "Show the maximum capacity and average"
    Wrong:   SELECT MAX(Capacity), AVG(Capacity) FROM stadium
    Right:   SELECT MAX(Capacity), Average FROM stadium (Average is a column!)
    
    Detects: "the average", "the total", "the sum" with definite article
    and checks if a matching column name exists.
    """
    if not schema:
        return spec
    
    question_lower = question.lower()
    
    # Patterns: "the average", "the total" - definite article suggests a column
    precomputed_patterns = [
        (r'\bthe\s+average\b', 'AVG', ['average', 'avg']),
        (r'\bthe\s+total\b', 'SUM', ['total', 'sum']),
        (r'\band\s+average\b', 'AVG', ['average', 'avg']),  # "max and average"
    ]
    
    # Get all columns from tables in the spec
    available_columns = {}
    for table_name in spec.from_tables:
        table = schema.get_table(table_name)
        if table:
            for col_name in table.columns:
                available_columns[col_name.lower()] = (table_name, col_name)
    
    new_select = []
    changed = False
    
    for sel in spec.select:
        replaced = False
        
        for pattern, agg_type, col_names in precomputed_patterns:
            if not re.search(pattern, question_lower):
                continue
            
            # Check if this select uses the aggregation
            if sel.aggregation and sel.aggregation.upper() == agg_type:
                base_col = sel.column.split(".")[-1].lower()
                plural_col = f"{base_col}s"
                if base_col.endswith("y"):
                    plural_col = f"{base_col[:-1]}ies"
                avg_column_pattern = (
                    re.search(rf"\baverage\s+(?:\w+\s+){{0,2}}{base_col}\b", question_lower)
                    or re.search(rf"\baverage\s+(?:\w+\s+){{0,2}}{plural_col}\b", question_lower)
                    or re.search(rf"\b{base_col}\s+average\b", question_lower)
                    or re.search(rf"\b{plural_col}\s+average\b", question_lower)
                )
                if avg_column_pattern:
                    continue
                # Check if a matching column exists
                for col_name in col_names:
                    if col_name in available_columns:
                        table_name, actual_col = available_columns[col_name]
                        logger.info("auto-fix: replacing %s(%s) with pre-computed column %s.%s",
                                   agg_type, sel.column, table_name, actual_col)
                        new_select.append(SelectExpr(
                            column=f"{table_name}.{actual_col}",
                            aggregation=None,  # No aggregation - it's a column
                            alias=sel.alias,
                            distinct=sel.distinct,
                        ))
                        changed = True
                        replaced = True
                        break
            if replaced:
                break
        
        if not replaced:
            new_select.append(sel)
    
    if changed:
        return Spec(
            select=new_select,
            from_tables=spec.from_tables,
            joins=spec.joins,
            where=spec.where,
            group_by=spec.group_by,
            having=spec.having,
            order_by=spec.order_by,
            limit=spec.limit,
            distinct=spec.distinct,
            assumptions=spec.assumptions + ["Auto-fixed: aggregation → pre-computed column"],
            ambiguities=spec.ambiguities,
            intent_summary=spec.intent_summary,
        )
    
    return spec


def _fix_extra_aggregation_in_select(spec: Spec, question: str) -> Spec:
    """Remove aggregation from SELECT when it's only needed for ORDER BY.
    
    Pattern: "Which year has the most concerts?"
    Wrong:   SELECT Year, COUNT(*) ... ORDER BY COUNT(*) DESC LIMIT 1
    Right:   SELECT Year ... ORDER BY COUNT(*) DESC LIMIT 1
    
    The aggregation is needed for ordering but shouldn't be in output.
    """
    question_lower = question.lower()
    
    # Check for superlative pattern: "which/what X has most/highest/least Y"
    superlative_words = ['most', 'highest', 'largest', 'greatest', 'maximum', 
                         'least', 'fewest', 'lowest', 'smallest', 'minimum']
    question_words = ['which', 'what', 'find', 'show', 'give', 'return']
    
    has_superlative = any(w in question_lower for w in superlative_words)
    has_question_word = any(w in question_lower for w in question_words)
    
    if not (has_superlative and has_question_word):
        return spec
    
    # Check if we have both grouped columns and aggregations in SELECT
    agg_selects = [s for s in spec.select if s.aggregation]
    non_agg_selects = [s for s in spec.select if not s.aggregation]
    
    if not agg_selects or not non_agg_selects:
        return spec
    
    # Check if ORDER BY uses aggregation (same pattern)
    order_by_str = ' '.join(o.column.upper() for o in spec.order_by) if spec.order_by else ''
    agg_keywords = ['COUNT', 'SUM', 'AVG', 'MIN', 'MAX']
    order_uses_agg = any(kw in order_by_str for kw in agg_keywords)
    
    # Also check if ORDER BY references an aggregation alias
    agg_aliases = {s.alias.lower() for s in agg_selects if s.alias}
    order_cols_lower = [o.column.lower() for o in spec.order_by] if spec.order_by else []
    order_uses_agg_alias = any(col in agg_aliases for col in order_cols_lower)
    
    # Also check if LIMIT 1 (typical for "which has most" queries)
    has_limit_1 = spec.limit == 1
    
    if order_uses_agg or order_uses_agg_alias or has_limit_1:
        # Remove aggregations from SELECT, keep only grouped/regular columns
        logger.info("auto-fix: removing aggregation from SELECT (superlative pattern)")
        return Spec(
            select=non_agg_selects,
            from_tables=spec.from_tables,
            joins=spec.joins,
            where=spec.where,
            group_by=spec.group_by,
            having=spec.having,
            order_by=spec.order_by,
            limit=spec.limit,
            distinct=spec.distinct,
            assumptions=spec.assumptions + ["Auto-fixed: removed aggregation from SELECT (only needed for ORDER BY)"],
            ambiguities=spec.ambiguities,
            intent_summary=spec.intent_summary,
        )
    
    return spec


def _fix_join_columns_via_fk(spec: Spec, schema: Optional[SchemaGraph]) -> Spec:
    """Fix join columns to match actual FK relationships.
    
    This catches cases where the LLM joins on columns with similar names
    but should actually use the FK-defined relationship.
    """
    if not schema or not spec.joins:
        return spec
    
    new_joins = []
    changed = False
    
    for join in spec.joins:
        if not join.on_left or not join.on_right:
            new_joins.append(join)
            continue
        
        # Parse current join columns
        if "." in join.on_left:
            left_table, left_col = join.on_left.rsplit(".", 1)
        else:
            left_table = spec.from_tables[0] if spec.from_tables else ""
            left_col = join.on_left
        
        if "." in join.on_right:
            right_table, right_col = join.on_right.rsplit(".", 1)
        else:
            right_table = join.table
            right_col = join.on_right
        
        correct_on_left = join.on_left
        correct_on_right = join.on_right
        
        for fk in schema.foreign_keys:
            # Check if left -> right matches FK
            if (fk.from_table.lower() == left_table.lower() and 
                fk.to_table.lower() == right_table.lower()):
                # FK exists: from_table.from_col -> to_table.to_col
                if (fk.from_column.lower() == left_col.lower() and 
                    fk.to_column.lower() == right_col.lower()):
                    break
                else:
                    # Tables match but columns don't - use correct FK columns
                    correct_on_left = f"{fk.from_table}.{fk.from_column}"
                    correct_on_right = f"{fk.to_table}.{fk.to_column}"
                    logger.info("auto-fix: join %s.%s = %s.%s → %s = %s (FK)",
                               left_table, left_col, right_table, right_col,
                               correct_on_left, correct_on_right)
                    changed = True
                    break
            # Check reverse: right -> left
            elif (fk.from_table.lower() == right_table.lower() and 
                  fk.to_table.lower() == left_table.lower()):
                if (fk.from_column.lower() == right_col.lower() and 
                    fk.to_column.lower() == left_col.lower()):
                    break
                else:
                    correct_on_left = f"{fk.to_table}.{fk.to_column}"
                    correct_on_right = f"{fk.from_table}.{fk.from_column}"
                    logger.info("auto-fix: join %s.%s = %s.%s → %s = %s (FK)",
                               left_table, left_col, right_table, right_col,
                               correct_on_left, correct_on_right)
                    changed = True
                    break
        
        new_joins.append(JoinSpec(
            table=join.table,
            join_type=join.join_type,
            on_left=correct_on_left,
            on_right=correct_on_right,
        ))
    
    if changed:
        return Spec(
            select=spec.select,
            from_tables=spec.from_tables,
            joins=new_joins,
            where=spec.where,
            group_by=spec.group_by,
            having=spec.having,
            order_by=spec.order_by,
            limit=spec.limit,
            distinct=spec.distinct,
            assumptions=spec.assumptions + ["Auto-fixed: join columns to match FK"],
            ambiguities=spec.ambiguities,
            intent_summary=spec.intent_summary,
        )
    
    return spec


def _remove_unused_tables_from_joins(spec: Spec) -> Spec:
    """Remove joins to tables whose columns aren't used anywhere.

    This catches cases where grounding included extra tables that aren't needed.
    """
    if not spec.joins:
        return spec
    if len(spec.joins) > 1:
        return spec
    
    # Collect all tables actually referenced in the spec
    used_tables = set()
    
    # Tables in SELECT
    for sel in spec.select:
        if "." in sel.column:
            used_tables.add(sel.column.split(".")[0].lower())
    
    # Tables in WHERE
    for w in spec.where:
        if "." in w.column:
            used_tables.add(w.column.split(".")[0].lower())
    
    # Tables in GROUP BY
    for g in spec.group_by:
        if "." in g:
            used_tables.add(g.split(".")[0].lower())
    
    # Tables in ORDER BY
    for o in spec.order_by:
        if "." in o.column:
            used_tables.add(o.column.split(".")[0].lower())
    
    # FROM tables are always used
    for t in spec.from_tables:
        used_tables.add(t.lower())
    
    # Filter joins to only keep those to used tables
    new_joins = []
    removed = []
    for join in spec.joins:
        if join.table.lower() in used_tables:
            new_joins.append(join)
        else:
            removed.append(join.table)
    
    if removed:
        logger.info("auto-fix: removing unused table joins: %s", removed)
        return Spec(
            select=spec.select,
            from_tables=spec.from_tables,
            joins=new_joins,
            where=spec.where,
            group_by=spec.group_by,
            having=spec.having,
            order_by=spec.order_by,
            limit=spec.limit,
            distinct=spec.distinct,
            assumptions=spec.assumptions + [f"Auto-fixed: removed unused joins to {removed}"],
            ambiguities=spec.ambiguities,
            intent_summary=spec.intent_summary,
        )
    
    return spec


def _remove_unmentioned_select_columns(spec: Spec, question: str) -> Spec:
    """Remove SELECT columns not mentioned in the question.
    
    Pattern: Question asks for "number of pets and student id"
    Wrong:   SELECT StuID, Fname, Lname, COUNT(*)
    Right:   SELECT StuID, COUNT(*)
    
    Keeps columns where column name (or part of it) appears in question.
    Always keeps aggregations (COUNT, SUM, etc.) as they match "number", "total", etc.
    """
    if len(spec.select) <= 1:
        return spec
    if not re.search(r'\b(only|just|exactly|solely)\b', question.lower()):
        return spec
    
    q_lower = question.lower()
    q_tokens = set(re.findall(r'[a-z]+', q_lower))
    
    # Map aggregations to question words
    agg_keywords = {
        'COUNT': ['count', 'number', 'how many', 'total'],
        'SUM': ['sum', 'total'],
        'AVG': ['average', 'avg', 'mean'],
        'MAX': ['maximum', 'max', 'highest', 'largest', 'most'],
        'MIN': ['minimum', 'min', 'lowest', 'smallest', 'least'],
    }
    
    def column_mentioned(sel: SelectExpr) -> bool:
        # Always keep aggregations if related word in question
        if sel.aggregation:
            keywords = agg_keywords.get(sel.aggregation.upper(), [])
            if any(kw in q_lower for kw in keywords):
                return True
        
        # Check if column name appears in question
        col_name = sel.column.split(".")[-1].lower() if "." in sel.column else sel.column.lower()
        
        # Direct match
        if col_name in q_tokens:
            return True
        
        # Substring match: "stuid" contains "stu" which is prefix of "student"
        # or "stuid" contains "id" which is in question
        col_parts = re.findall(r'[a-z]+', col_name)
        for part in col_parts:
            # Check if this part appears in question (even if short like "id")
            if part in q_tokens:
                return True
            # Check if part is prefix/suffix of any question token
            for qt in q_tokens:
                if len(qt) >= 4 and (qt.startswith(part) or qt.endswith(part)):
                    return True
                if len(part) >= 4 and (part.startswith(qt) or part.endswith(qt)):
                    return True
        
        # Check alias if present
        if sel.alias:
            alias_lower = sel.alias.lower()
            if alias_lower in q_tokens or any(p in q_tokens for p in re.findall(r'[a-z]+', alias_lower)):
                return True
        
        return False
    
    new_select = [s for s in spec.select if column_mentioned(s)]
    
    # Don't remove all columns
    if not new_select:
        return spec
    
    removed = [s.column for s in spec.select if s not in new_select]
    if removed:
        logger.info("auto-fix: removing unmentioned columns from SELECT: %s", removed)
        return Spec(
            select=new_select,
            from_tables=spec.from_tables,
            joins=spec.joins,
            where=spec.where,
            group_by=spec.group_by,
            having=spec.having,
            order_by=spec.order_by,
            limit=spec.limit,
            distinct=spec.distinct,
            assumptions=spec.assumptions + [f"Auto-fixed: removed unmentioned columns {removed}"],
            ambiguities=spec.ambiguities,
            intent_summary=spec.intent_summary,
        )
    
    return spec


def _fix_what_is_the_x_select(spec: Spec, question: str, schema: Optional[SchemaGraph]) -> Spec:
    """Fix SELECT to include the X from 'What is the X' questions.
    
    Pattern: Question asks "What is the year..." but SELECT has stadium.Name
    Fix: Replace with column containing 'year' from available tables
    """
    if not schema:
        return spec
    
    q_lower = question.lower()
    
    # Match "What is the X" or "Which X has"
    match = re.search(r'what\s+is\s+the\s+(\w+)', q_lower)
    if not match:
        match = re.search(r'which\s+(\w+)\s+has', q_lower)
    if not match:
        return spec
    
    target_word = match.group(1).lower()
    
    # Check if any SELECT column contains the target word
    for sel in spec.select:
        col_name = sel.column.lower()
        if target_word in col_name:
            return spec  # Already has the right column
    
    # Look for a column with target word in from_tables or joined tables
    tables_to_check = list(spec.from_tables) + [j.table for j in spec.joins]
    for table_name in tables_to_check:
        table = schema.get_table(table_name)
        if not table:
            continue
        for col_name in table.columns:
            if target_word in col_name.lower():
                # Found a matching column - replace SELECT
                logger.info("auto-fix: 'What is the %s' → selecting %s.%s", 
                           target_word, table_name, col_name)
                new_select = [SelectExpr(column=f"{table_name}.{col_name}")]
                return Spec(
                    select=new_select,
                    from_tables=spec.from_tables,
                    joins=spec.joins,
                    where=spec.where,
                    group_by=[f"{table_name}.{col_name}"] if spec.group_by else [],
                    having=spec.having,
                    order_by=spec.order_by,
                    limit=spec.limit,
                    distinct=spec.distinct,
                    assumptions=spec.assumptions + [f"Auto-fixed: 'What is the {target_word}' → {table_name}.{col_name}"],
                    ambiguities=spec.ambiguities,
                    intent_summary=spec.intent_summary,
                )
    
    return spec


# ---------------------------------------------------------------------------
# Entity-attribute DISTINCT inference
# ---------------------------------------------------------------------------
#
# We mark a query as the "entity-attribute" pattern when the question asks for
# one or more attributes of a single entity, looked up indirectly through
# another table. Concretely:
#
#   - all SELECT columns belong to the same non-bridge table,
#   - the FROM clause joins at least one other table (so duplicates are
#     possible whenever the join target is on the many-side of a many-to-one
#     or many-to-many relationship),
#   - the question uses entity-attribute phrasing such as "the X of Y",
#     "what is/are the X of Y", or "list X of Y" — not aggregation phrasing.
#
# Aggregations and GROUP BY queries are excluded because they already handle
# multiplicity. Single-table queries are excluded because there's no join that
# could introduce duplicates.

# Phrases that imply the answer is a unique attribute of a single entity.
_ENTITY_ATTRIBUTE_PATTERNS = (
    re.compile(r"\bthe\s+\w+(?:\s+\w+){0,4}\s+of\s+(?:the\s+)?\w+", re.IGNORECASE),
    re.compile(r"\bwhat\s+(?:is|are)\s+the\s+\w+(?:\s+\w+){0,4}\s+of\b", re.IGNORECASE),
    re.compile(r"\blist\s+(?:the\s+)?\w+(?:\s+\w+){0,4}\s+of\b", re.IGNORECASE),
    re.compile(r"\b(?:give|show|return|find|tell)\s+(?:me\s+)?(?:the\s+)?\w+(?:\s+\w+){0,4}\s+of\b", re.IGNORECASE),
    re.compile(r"\bfor\s+the\s+\w+(?:\s+\w+){0,4}\b.*\b(?:show|return|give|list|find)\b", re.IGNORECASE),
)

# Phrases that signal the question is an aggregation / count, in which case
# DISTINCT must NOT be auto-added (aggregations already handle multiplicity).
_AGGREGATION_PHRASES = (
    "how many", "count of", "number of",
    "average", "avg", "mean",
    "sum of", "total of", " total ",
    "maximum", "minimum", "highest", "lowest",
)


def _question_implies_unique_attribute(question: str) -> bool:
    """True when the question reads as 'the/list/what-is X of Y'."""
    q_lower = question.lower()
    if any(phrase in q_lower for phrase in _AGGREGATION_PHRASES):
        return False
    return any(pat.search(question) for pat in _ENTITY_ATTRIBUTE_PATTERNS)


def _select_tables_from_spec(spec: Spec) -> set:
    """Tables explicitly referenced in the SELECT list (qualified columns)."""
    tables: set = set()
    for sel in spec.select:
        col = sel.column or ""
        # Skip expressions / functions / window calls — they don't contribute
        # a single owning table and would defeat the "single entity" check.
        if "(" in col or "||" in col or "*" in col.split(".")[-1]:
            continue
        if "." in col:
            tables.add(col.split(".")[0].lower())
    return tables


def _join_can_introduce_duplicates(spec: Spec, schema: Optional[SchemaGraph]) -> bool:
    """A JOIN can produce duplicates whenever the join target's join column
    is not unique on at least one side (i.e., not the PK of that side).
    Without schema info we conservatively assume any explicit JOIN can
    introduce duplicates, which matches typical many-to-one entity lookups.
    """
    if not spec.joins:
        return False
    if schema is None:
        return True

    for join in spec.joins:
        # Resolve which side is the PK side.
        left_table, left_col = (join.on_left.split(".", 1) + [""])[:2] if "." in join.on_left else ("", join.on_left)
        right_table, right_col = (join.on_right.split(".", 1) + [""])[:2] if "." in join.on_right else ("", join.on_right)

        left_pk = schema.is_primary_key(left_table, left_col) if left_table and left_col else False
        right_pk = schema.is_primary_key(right_table, right_col) if right_table and right_col else False

        # If neither side is a PK on its join column the relationship can be
        # many-to-many and certainly produces duplicates.
        if not left_pk and not right_pk:
            return True

        # Even when one side is the PK (many-to-one), the other side can
        # contribute duplicates when we're filtering by a non-key attribute.
        # Concretely: SELECT a.x FROM events e JOIN places a ON e.place_id=a.id
        # WHERE e.name='X' returns one row per matching event. Duplicates are
        # possible if multiple events share the same place.
        if left_pk and not right_pk:
            return True
        if right_pk and not left_pk:
            return True

    return False


def _infer_distinct(
    spec: Spec,
    evidence: Evidence,
    schema_graph: Optional[SchemaGraph],
    question: str = "",
) -> bool:
    """Decide whether DISTINCT should be set for an entity-attribute query.

    Conditions (all must hold):
      1. spec.distinct is currently False.
      2. No aggregation in SELECT and no GROUP BY (those handle duplicates).
      3. spec has at least one explicit JOIN (so duplicates are possible).
      4. All qualified SELECT columns come from a SINGLE table that is not
         the bridge (i.e., the table doesn't appear only as a join hop).
      5. The qualified select-table is one of the FROM/JOIN tables.
      6. The question phrasing implies a unique attribute of an entity
         ("the X of Y", "what is the X of Y", "list X of Y").

    ``question`` is the natural-language question; when omitted we skip the
    phrasing check and rely on the structural conditions alone (this matches
    callers that have evidence but no question text). The accord builder
    appends an assumption when this fires so the rationale is preserved
    end-to-end.
    """
    # 1. already DISTINCT
    if spec.distinct:
        return False

    # 2. aggregation / group by → don't touch
    if any(s.aggregation for s in spec.select):
        return False
    if spec.group_by:
        return False

    # Pivot queries do their own aggregation; skip.
    if spec.pivot is not None:
        return False

    # 3. need a join to introduce duplicates
    if not spec.joins:
        return False

    # We need qualified SELECT columns to know which table they belong to.
    select_tables = _select_tables_from_spec(spec)
    if not select_tables:
        return False

    # 4. all SELECT columns must come from the SAME entity table.
    if len(select_tables) > 1:
        return False

    select_table = next(iter(select_tables))

    # 5. that entity table must actually be in the query.
    referenced_tables = {t.lower() for t in spec.from_tables}
    for j in spec.joins:
        referenced_tables.add(j.table.lower())
    if select_table not in referenced_tables:
        return False

    # 6. question phrasing must imply a unique attribute, not aggregation.
    if question and not _question_implies_unique_attribute(question):
        return False

    # 3b. confirm the join shape really can produce duplicates.
    if not _join_can_introduce_duplicates(spec, schema_graph):
        return False

    return True


# ---------------------------------------------------------------------------
# RANK() / window-function inference
# ---------------------------------------------------------------------------
#
# When a user asks for an explicit rank ("rank the players by score", "with
# their rank"), the gold SQL typically materializes RANK() OVER (ORDER BY ...)
# as a column. ORDER BY alone doesn't reproduce that — it only sorts rows.
#
# We avoid:
#   - "top N" / "first N" — those are LIMIT, not RANK.
#   - aggregation / GROUP BY queries — RANK on a grouped result is ambiguous.
#   - inventing a new metric — the metric must already appear in SELECT.

# Trigger phrases that mean "give me each row's rank as a column".
_RANK_TRIGGER_RE = re.compile(
    r"\b(?:"
    r"rank(?:ing|s|ed)?(?:\s+of)?"
    r"|with\s+(?:their|the)\s+rank"
    r"|place\s+of"          # positional "place" ("place of each runner")
    r"|ranked\s+by"
    r")\b",
    re.IGNORECASE,
)

# "top 5" / "first 3" → LIMIT, not RANK.
_TOP_N_RE = re.compile(r"\b(?:top|first|last|bottom)\s+\d+\b", re.IGNORECASE)


def _infer_window_rank(question: str, spec: Spec) -> Optional[SelectExpr]:
    """Return a SelectExpr for RANK() OVER (ORDER BY <metric> <dir>) when
    the question explicitly asks for a rank column.

    The rank metric is taken from the spec's existing ORDER BY (preferred) or
    from a numeric column already present in the SELECT list. We never invent
    a new metric.

    Returns None when:
      - the trigger phrase isn't present,
      - the question is "top N" / "first N" (LIMIT only),
      - the spec is an aggregation / GROUP BY query,
      - no usable metric column is available.
    """
    if not question:
        return None

    # Don't fire for "top 5" / "first 3" — those are LIMIT-only.
    if _TOP_N_RE.search(question):
        return None

    if not _RANK_TRIGGER_RE.search(question):
        return None

    # Aggregation queries handle ranking via ORDER BY of the aggregate,
    # not via a window function.
    if any(s.aggregation for s in spec.select):
        return None
    if spec.group_by:
        return None

    # Already has a window function in SELECT? Don't double-add.
    for sel in spec.select:
        col_upper = (sel.column or "").upper()
        if "OVER (" in col_upper or "OVER(" in col_upper:
            return None

    # Resolve the metric to rank by. Preference:
    #   1. spec.order_by[0] (the user/LLM already chose how to sort),
    #   2. otherwise, a numeric-looking column already in SELECT.
    metric: Optional[str] = None
    direction = "DESC"

    if spec.order_by:
        first_order = spec.order_by[0]
        metric = first_order.column
        direction = (first_order.direction or "DESC").upper()
    else:
        # Look for a metric-shaped column in SELECT (one with no aggregation,
        # no expression, that isn't a name/title/id column).
        metric_keywords = (
            "score", "amount", "value", "price", "rating", "salary",
            "points", "total", "count", "quantity",
        )
        for sel in spec.select:
            col = sel.column or ""
            if "(" in col or "||" in col or "*" in col:
                continue
            base = col.split(".")[-1].lower()
            if base in ("name", "title", "id", "label") or base.endswith("_id"):
                continue
            if any(kw in base for kw in metric_keywords):
                metric = col
                break

    if not metric:
        return None

    # Build a stable alias from the metric column name.
    base_name = metric.split(".")[-1].lower()
    base_name = re.sub(r"[^a-z0-9]+", "_", base_name).strip("_") or "value"
    alias = f"{base_name}_rank"

    # Compose the SQL fragment. We embed it directly in the column field;
    # _render_select_expr will pass it through verbatim because there's no
    # aggregation, and the spec validator skips RANK/OVER as non-column tokens.
    expr = f"RANK() OVER (ORDER BY {metric} {direction}) AS {alias}"

    return SelectExpr(column=expr, aggregation=None, alias=None, distinct=False)


def _should_add_distinct(spec: Spec, schema: Optional[SchemaGraph]) -> bool:
    """Detect if DISTINCT should be added to avoid duplicate rows.
    
    Returns True when:
    - No aggregation functions used (aggregations handle duplicates)
    - No GROUP BY clause
    - Joins through junction/bridge tables (many-to-many relationships)
    - Select columns are from one side only (not from junction table)
    
    Example: selecting an entity attribute through a many-to-many bridge join
    can duplicate rows and may require DISTINCT.
    """
    # Already has DISTINCT
    if spec.distinct:
        return False
    
    # Has aggregation - no need for DISTINCT
    if any(s.aggregation for s in spec.select):
        return False
    
    # Has GROUP BY - handles duplicates
    if spec.group_by:
        return False
    
    # No joins - no duplicate risk from joins
    if not spec.joins:
        return False
    
    # Check if we're joining through a junction table (many-to-many)
    # Junction tables typically have FKs to 2+ other tables and mostly just FK columns
    if not schema:
        return False
    
    all_tables = set(t.lower() for t in spec.from_tables)
    for j in spec.joins:
        all_tables.add(j.table.lower())
    
    # Get tables we're selecting from
    select_tables = set()
    for s in spec.select:
        if '.' in s.column:
            select_tables.add(s.column.split('.')[0].lower())
    
    # Find potential junction tables (tables we join but don't select from)
    joined_not_selected = all_tables - select_tables - set(t.lower() for t in spec.from_tables[:1])
    
    # Check if any joined table is a junction table (has FKs to 2+ of our tables)
    for table_name in joined_not_selected:
        table = schema.get_table(table_name)
        if not table:
            continue
        
        # Count FKs from this table to other tables in our query
        fk_targets = set()
        for fk in schema.foreign_keys:
            if fk.from_table.lower() == table_name:
                if fk.to_table.lower() in all_tables:
                    fk_targets.add(fk.to_table.lower())
        
        # If this table has FKs to 2+ of our tables, it's likely a junction table
        if len(fk_targets) >= 2:
            logger.debug("detected junction table %s (FKs to %s), suggesting DISTINCT", table_name, fk_targets)
            return True
    
    return False


def _question_requests_distinct(question: str) -> bool:
    q_lower = question.lower()
    return any(word in q_lower for word in ("distinct", "different", "unique"))


def _check_question_table_alignment(question: str, spec: Spec, schema: SchemaGraph) -> Optional[str]:
    """Check if the selected tables plausibly match the question's entities.
    
    Returns an error message if there's a mismatch, None if OK.
    This is a heuristic check to catch obvious table/entity mismatches.
    """
    question_lower = question.lower()
    
    # Extract key tokens from the question.
    question_words = set(re.findall(r'\b[a-z]+\b', question_lower))
    
    # Get tables used in the spec.
    selected_tables = set(t.lower() for t in spec.from_tables)
    for j in spec.joins:
        selected_tables.add(j.table.lower())
    
    # Build a set of concepts covered by selected tables.
    covered_concepts = set()
    for table_name in selected_tables:
        covered_concepts.add(table_name)
        covered_concepts.add(table_name.rstrip('s'))
        covered_concepts.add(f"{table_name}s")
        
        # Add column names from this table.
        table = schema.get_table(table_name)
        if table:
            for col_name in table.columns:
                covered_concepts.add(col_name.lower())
    
    # Derive entity indicators from schema table names instead of a static vocabulary.
    schema_entities = set()
    stopwords = {"table", "data", "info", "list", "record", "records", "row", "rows"}
    for table_name in schema.tables:
        tokens = re.findall(r"[a-z]+", table_name.lower())
        for token in tokens:
            if len(token) < 3 or token in stopwords:
                continue
            schema_entities.add(token)
            schema_entities.add(token.rstrip("s"))
            schema_entities.add(f"{token}s")

    question_entities = question_words & schema_entities
    
    if question_entities:
        # Check if at least one question entity is covered.
        matched = False
        for entity in question_entities:
            if entity in covered_concepts or entity.rstrip('s') in covered_concepts:
                matched = True
                break
        
        if not matched:
            available_tables = list(schema.tables.keys())
            return (f"Question mentions '{', '.join(question_entities)}' but you used tables "
                   f"({', '.join(selected_tables)}) which don't seem related. "
                   f"Available tables are: {available_tables}. Use one of these.")
    
    return None


def _sample_column_values(db_path: str, table: str, column: str, limit: int = 50) -> List[str]:
    """Sample distinct values from a column to understand data format."""
    import sqlite3
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        # Get distinct values (sample)
        cursor.execute(f"SELECT DISTINCT {column} FROM {table} WHERE {column} IS NOT NULL LIMIT ?", (limit,))
        values = [str(row[0]) for row in cursor.fetchall()]
        conn.close()
        return values
    except Exception as e:
        logger.debug("Failed to sample column values: %s", e)
        return []


def _value_exists_in_db(db_path: str, table: str, column: str, value: str) -> Optional[str]:
    """Check if a value exists in the database. Returns actual value if found (for case correction)."""
    import sqlite3
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        # Case-insensitive check, return actual value from DB
        cursor.execute(
            f"SELECT {column} FROM {table} WHERE LOWER({column}) = LOWER(?) LIMIT 1",
            (value,)
        )
        row = cursor.fetchone()
        conn.close()
        if row:
            return str(row[0])
        return None
    except Exception as e:
        logger.debug("Failed to check value existence: %s", e)
        return None


def _fuzzy_match_value(value: str, candidates: List[str], threshold: float = 0.5) -> Optional[str]:
    """Find the best matching candidate for a value using simple similarity.
    
    Returns the best match if similarity >= threshold, else None.
    Handles cases like 'French' → 'France' by looking at character overlap
    and common prefix patterns.
    """
    if not candidates:
        return None
    
    value_lower = value.lower().strip()
    
    # First try exact match (case-insensitive)
    for candidate in candidates:
        if candidate.lower() == value_lower:
            return candidate
    
    # Score all candidates and pick the best one above threshold
    best_match = None
    best_score = 0.0
    
    for candidate in candidates:
        cand_lower = candidate.lower()
        
        if len(cand_lower) == 0 or len(value_lower) == 0:
            continue
        
        # Calculate similarity using multiple signals:
        
        # 1. Common prefix length
        common_prefix = 0
        for a, b in zip(value_lower, cand_lower):
            if a == b:
                common_prefix += 1
            else:
                break
        
        # 2. Character overlap (Jaccard-like)
        value_chars = set(value_lower)
        cand_chars = set(cand_lower)
        intersection = len(value_chars & cand_chars)
        union = len(value_chars | cand_chars)
        char_overlap = intersection / union if union > 0 else 0
        
        # 3. Length similarity
        len_ratio = min(len(value_lower), len(cand_lower)) / max(len(value_lower), len(cand_lower))
        
        # 4. First 2 chars match bonus (handles "Fr" in French/France)
        first_two_match = 1.0 if value_lower[:2] == cand_lower[:2] else 0.0
        
        # Combined score (weighted)
        # - Common prefix is important
        # - Character overlap catches anagram-like similarity
        # - First two chars matching is a strong signal for related words
        max_len = max(len(value_lower), len(cand_lower))
        prefix_score = common_prefix / max_len
        
        score = (
            prefix_score * 0.3 +
            char_overlap * 0.3 +
            len_ratio * 0.1 +
            first_two_match * 0.3
        )
        
        if score > best_score:
            best_score = score
            best_match = candidate
    
    # Return best match if above threshold
    if best_score >= threshold:
        return best_match
    
    return None


@dataclass
class FilterValueResult:
    """Result of filter value normalization."""
    value: str
    matched: bool
    available_values: List[str] = field(default_factory=list)
    error: Optional[str] = None
    # If value was found in a different column than requested
    found_in_column: Optional[str] = None


def _ask_llm_for_value_alternatives(
    value: str,
    column: str,
    available_values: List[str],
    llm: LLMClient,
) -> List[str]:
    """Ask LLM to generate alternative values that might match the intent.
    
    E.g., 'american' → ['USA', 'US', 'United States', 'America', 'American']
    """
    prompt = f"""The user asked to filter by "{value}" in the {column} column, but this exact value doesn't exist in the data.

Available values in the column (sample): {available_values[:20]}

Generate a list of alternative values that might represent what the user meant by "{value}".
Think about:
- Abbreviations (USA, US, UK, etc.)
- Full names vs short names
- Different spellings or formats
- Related terms

Return ONLY a JSON array of strings, no explanation. Example: ["USA", "US", "United States"]"""

    try:
        response = llm.complete(prompt)
        # Extract JSON array from response
        match = re.search(r'\[.*?\]', response, re.DOTALL)
        if match:
            alternatives = json.loads(match.group())
            if isinstance(alternatives, list):
                return [str(a) for a in alternatives]
    except Exception as e:
        logger.debug("failed to get value alternatives from LLM: %s", e)
    
    return []


def _ask_llm_for_alternative_columns(
    value: str,
    tried_column: str,
    schema: SchemaGraph,
    llm: LLMClient,
) -> List[str]:
    """Ask LLM which other columns might contain the value we're looking for.
    
    If we can't find 'american' in 'country', maybe it's in 'nationality' or 'origin'.
    """
    # Build a list of candidate columns from the schema
    all_columns = []
    for table_name, table in schema.tables.items():
        for col in table.columns:
            all_columns.append(f"{table_name}.{col}")
    
    prompt = f"""I'm looking for "{value}" but couldn't find it in the "{tried_column}" column.

Available columns in the database:
{chr(10).join(all_columns[:50])}

Which other columns might contain a value like "{value}"? Think about:
- Similar semantic meaning (country vs nationality vs origin)
- The value might be stored differently in another column
- Maybe the wrong table was selected

Return ONLY a JSON array of column names to try, in order of likelihood. Example: ["singer.nationality", "person.origin"]
Return empty array [] if no other columns seem relevant."""

    try:
        response = llm.complete(prompt)
        match = re.search(r'\[.*?\]', response, re.DOTALL)
        if match:
            columns = json.loads(match.group())
            if isinstance(columns, list):
                return [str(c) for c in columns if c != tried_column]
    except Exception as e:
        logger.debug("failed to get alternative columns from LLM: %s", e)
    
    return []


def _is_non_categorical_value(value: str) -> bool:
    """Check if a value is NOT a categorical value that should be matched against data.
    
    Returns True for:
    - Numeric values (20, 3.14)
    - SQL expressions/subqueries (SELECT ..., AVG(...), etc.)
    - NULL, TRUE, FALSE
    - Array/list values like ['2014', '2015'] (should become IN clause)
    
    These should NOT be fuzzy matched against sampled categorical data.
    """
    value_clean = value.strip("'\"").strip()
    
    # Array/list values - these should be handled as IN clause, not fuzzy matched
    if value_clean.startswith('[') and value_clean.endswith(']'):
        return True
    
    # Numeric
    try:
        float(value_clean)
        return True
    except (ValueError, TypeError):
        pass
    
    # SQL keywords/expressions - don't try to match these
    sql_patterns = ['select', 'avg(', 'sum(', 'count(', 'min(', 'max(', 
                    'null', 'true', 'false', '(select']
    value_lower = value_clean.lower()
    if any(pattern in value_lower for pattern in sql_patterns):
        return True
    
    # Looks like a subquery or function call
    if value_clean.startswith('(') and value_clean.endswith(')'):
        return True
    
    return False


def _check_numeric_range(db_path: str, table: str, column: str, value: float) -> Optional[str]:
    """Check if a numeric value is plausible for a column. Returns warning if suspicious."""
    import sqlite3
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(f"SELECT MIN({column}), MAX({column}), AVG({column}) FROM {table} WHERE {column} IS NOT NULL")
        row = cursor.fetchone()
        conn.close()
        
        if row and row[0] is not None:
            min_val, max_val = float(row[0]), float(row[1])
            
            # Check if value is wildly out of range (order of magnitude different)
            if max_val > 0 and value > max_val * 100:
                return f"Value {value} seems too large for {column} (range: {min_val}-{max_val}). Wrong column or unit?"
            if min_val > 0 and value < min_val / 100:
                return f"Value {value} seems too small for {column} (range: {min_val}-{max_val}). Wrong column or unit?"
            
            # Value is plausible - no warning
            return None
    except Exception as e:
        logger.debug("Failed to check numeric range: %s", e)
    return None


def _normalize_filter_value(
    column: str, 
    value: str, 
    schema: SchemaGraph,
    db_path: Optional[str] = None,
    llm: Optional[LLMClient] = None,
) -> FilterValueResult:
    """Normalize filter values by checking actual data in the database.
    
    For CATEGORICAL values: samples column and fuzzy matches, asks LLM for alternatives.
    For NUMERIC values: checks if value is plausible for the column's range (doesn't change it).
    
    Returns a FilterValueResult with:
    - value: the (possibly normalized) value to use
    - matched: whether the value was found/matched in the data
    - available_values: sample of actual values (for error messages)
    - error: error message if value couldn't be matched
    """
    value_clean = value.strip("'\"")
    
    # Check if this is NOT a categorical value (numeric, subquery, SQL expression)
    # These should not be fuzzy matched against sampled data
    if _is_non_categorical_value(value_clean):
        if db_path:
            # Parse table.column
            if "." in column:
                table_name, col_name = column.split(".", 1)
            else:
                table_name = None
                col_name = column
                for tbl_name, tbl in schema.tables.items():
                    if col_name.lower() in [c.lower() for c in tbl.columns]:
                        table_name = tbl_name
                        break
            
            if table_name:
                # Only check numeric range for actual numbers, not subqueries
                try:
                    numeric_val = float(value_clean)
                    warning = _check_numeric_range(db_path, table_name, col_name, numeric_val)
                    if warning:
                        logger.warning("numeric range check: %s", warning)
                        return FilterValueResult(
                            value=value_clean,
                            matched=False,
                            error=warning
                        )
                except ValueError:
                    pass  # Not a simple number (e.g., subquery) - skip range check
        
        # Non-categorical value - use as-is (don't try to match numbers/subqueries)
        return FilterValueResult(value=value_clean, matched=True)
    
    # CATEGORICAL value handling below
    # If we have database access, sample actual values
    if db_path:
        # Parse table.column format
        if "." in column:
            table_name, col_name = column.split(".", 1)
        else:
            # Try to find which table has this column
            table_name = None
            col_name = column
            for tbl_name, tbl in schema.tables.items():
                if col_name.lower() in [c.lower() for c in tbl.columns]:
                    table_name = tbl_name
                    break
        
        if table_name:
            # Sample values from the column
            actual_values = _sample_column_values(db_path, table_name, col_name)
            
            if actual_values:
                # First check exact match (case-insensitive)
                for av in actual_values:
                    if av.lower() == value_clean.lower():
                        return FilterValueResult(value=av, matched=True, available_values=actual_values)
                
                # Try fuzzy match
                match = _fuzzy_match_value(value_clean, actual_values)
                if match:
                    logger.info("normalized filter value via fuzzy match: '%s' → '%s'", value_clean, match)
                    return FilterValueResult(value=match, matched=True, available_values=actual_values)
                
                # Fuzzy match failed - ask LLM to generate alternatives to try
                if llm and db_path and table_name:
                    logger.info("fuzzy match failed for '%s', asking LLM for alternatives", value_clean)
                    alternatives = _ask_llm_for_value_alternatives(
                        value_clean, column, actual_values, llm
                    )
                    logger.debug("LLM suggested alternatives: %s", alternatives)
                    
                    # Try each alternative by querying the actual database
                    for alt in alternatives:
                        actual_value = _value_exists_in_db(db_path, table_name, col_name, alt)
                        if actual_value:
                            logger.info("LLM alternative found in DB: '%s' → '%s' → '%s'", value_clean, alt, actual_value)
                            return FilterValueResult(value=actual_value, matched=True, available_values=actual_values)
                    
                    # Still not found - maybe we're looking in the wrong column entirely
                    logger.info("alternatives exhausted in '%s', checking if wrong column", column)
                    alt_columns = _ask_llm_for_alternative_columns(value_clean, column, schema, llm)
                    logger.debug("LLM suggested alternative columns: %s", alt_columns)
                    
                    for alt_col in alt_columns:
                        # Parse table.column
                        if "." in alt_col:
                            alt_table, alt_col_name = alt_col.split(".", 1)
                        else:
                            continue  # Need full table.column format
                        
                        # Check if value exists in this column
                        actual_value = _value_exists_in_db(db_path, alt_table, alt_col_name, value_clean)
                        if actual_value:
                            logger.warning(
                                "Value '%s' found in %s.%s instead of %s - spec may have wrong column!",
                                value_clean, alt_table, alt_col_name, column
                            )
                            return FilterValueResult(
                                value=actual_value,
                                matched=True,
                                available_values=actual_values,
                                found_in_column=f"{alt_table}.{alt_col_name}"
                            )
                        
                        # Try the alternatives in this column too
                        for alt in alternatives:
                            actual_value = _value_exists_in_db(db_path, alt_table, alt_col_name, alt)
                            if actual_value:
                                logger.warning(
                                    "Value '%s' (as '%s') found in %s.%s instead of %s",
                                    value_clean, alt, alt_table, alt_col_name, column
                                )
                                return FilterValueResult(
                                    value=actual_value,
                                    matched=True,
                                    available_values=actual_values,
                                    found_in_column=f"{alt_table}.{alt_col_name}"
                                )
                
                # No match found anywhere - return error with available values
                sample_display = actual_values[:10]  # Show up to 10 examples
                return FilterValueResult(
                    value=value_clean,
                    matched=False,
                    available_values=actual_values,
                    error=f"Value '{value_clean}' not found in {column}. Available values include: {sample_display}"
                )
    
    # No db access - return original value as-is
    return FilterValueResult(value=value_clean, matched=True, available_values=[])


def _try_repair_spec(
    spec: Spec,
    validation_result: "SpecValidationResult",
    schema: SchemaGraph,
    evidence: Evidence,
) -> Spec:
    """Attempt to repair a spec based on validation errors."""
    # Collect problematic elements
    bad_tables = set()
    bad_columns = set()
    
    for err in validation_result.errors:
        if err.category == "table":
            # Extract table name from message
            if "'" in err.message:
                bad_tables.add(err.message.split("'")[1])
        elif err.category == "column":
            if "'" in err.message:
                bad_columns.add(err.message.split("'")[1])
    
    if not bad_tables and not bad_columns:
        return spec  # Nothing to repair
    
    # Try to fix tables - replace with closest match from schema
    new_from_tables = []
    for table in spec.from_tables:
        if table.lower() in [t.lower() for t in bad_tables]:
            # Try to find similar table
            for schema_table in schema.tables:
                if schema_table.lower().startswith(table.lower()[:3]):
                    new_from_tables.append(schema_table)
                    logger.info("repaired table %s -> %s", table, schema_table)
                    break
            else:
                # Keep original if no match (will fail validation)
                new_from_tables.append(table)
        else:
            new_from_tables.append(table)
    
    # Try to fix columns - find in actual schema
    def fix_column(col: str) -> str:
        if col == "*":
            return col
        if col.lower() not in [c.lower() for c in bad_columns]:
            return col
        
        # Try to find column in schema
        col_simple = col.split(".")[-1].lower()
        for table_name in new_from_tables + [j.table for j in spec.joins]:
            table = schema.get_table(table_name)
            if table:
                for schema_col in table.columns:
                    if schema_col.lower() == col_simple:
                        return f"{table_name}.{schema_col}"
        return col  # Keep original if not found
    
    new_select = [
        SelectExpr(
            column=fix_column(s.column),
            aggregation=s.aggregation,
            alias=s.alias,
            distinct=s.distinct,
        )
        for s in spec.select
    ]
    
    new_where = [
        FilterSpec(
            column=fix_column(f.column),
            op=f.op,
            value=f.value,
            value_type=f.value_type,
        )
        for f in spec.where
    ]
    
    return Spec(
        select=new_select,
        from_tables=new_from_tables,
        joins=spec.joins,
        where=new_where,
        group_by=[fix_column(g) for g in spec.group_by],
        having=spec.having,
        order_by=spec.order_by,
        limit=spec.limit,
        distinct=spec.distinct,
        assumptions=spec.assumptions + ["Auto-repaired invalid table/column references"],
        ambiguities=spec.ambiguities,
        intent_summary=spec.intent_summary,
    )


def build_spec(
    task: Task,
    evidence: Evidence,
    llm: Optional[LLMClient] = None,
    schema: Optional[SchemaGraph] = None,
    registry: Optional["ModelRegistry"] = None,
    max_retries: int = 2,
) -> Spec:
    # Resolve provider: registry takes precedence over llm
    if registry is not None:
        from ..model_registry import ModelRole
        provider = registry.get_with_fallback(ModelRole.REASONER)
        complete_json = provider.complete_json
    elif llm is not None:
        complete_json = llm.complete_json
    else:
        return _heuristic_spec(task, evidence)
    
    history = ""
    if task.meta and task.meta.get("history"):
        raw_history = task.meta.get("history")
        if isinstance(raw_history, list):
            history = "Conversation history:\n" + "\n".join(str(item) for item in raw_history) + "\n"
        else:
            history = f"Conversation history: {raw_history}\n"
    
    knowledge = ""
    if task.meta and task.meta.get("external_knowledge"):
        raw_knowledge = task.meta.get("external_knowledge")
        if isinstance(raw_knowledge, list):
            knowledge = "External knowledge:\n" + "\n".join(str(item) for item in raw_knowledge) + "\n"
        else:
            knowledge = f"External knowledge: {raw_knowledge}\n"

    # Surface deterministic value-mapping constraints derived from evidence.
    # These hints come from the grounding agent (Evidence.notes) and tell the
    # spec builder that a natural-language phrase in the question must be
    # encoded as a specific literal value in a specific column.
    from .evidence_parser import parse_value_mapping_notes
    value_mappings = parse_value_mapping_notes(list(evidence.notes))
    if value_mappings:
        lines = ["Value-substitution constraints (HARD — apply when phrase appears in question):"]
        for phrase, hint, value in value_mappings:
            phrase_part = f"the question phrase '{phrase}'" if phrase else "the relevant question phrase"
            hint_part = f" in column {hint}" if hint else ""
            lines.append(f"- {phrase_part} must be encoded as literal '{value}'{hint_part}.")
        knowledge += "\n".join(lines) + "\n"

    repair_feedback = ""
    if task.meta and task.meta.get("repair_feedback"):
        raw_feedback = task.meta.get("repair_feedback")
        if isinstance(raw_feedback, list):
            repair_feedback = "Repair feedback:\n" + "\n".join(str(item) for item in raw_feedback) + "\n"
        else:
            repair_feedback = f"Repair feedback: {raw_feedback}\n"
    
    # Build detailed schema for prompt
    schema_detail = ""
    if schema is not None:
        schema_detail = _build_schema_detail(schema, evidence)
    else:
        # Fallback to simple list
        schema_detail = f"Tables: {', '.join(evidence.tables)}\nColumns: {', '.join(evidence.columns[:50])}"
    
    from ..dialect_guidance import get_dialect_guidance
    dialect_hint = get_dialect_guidance(task.dialect)
    prompt = _SPEC_PROMPT.format(
        question=task.question,
        history=history,
        knowledge=knowledge,
        repair_feedback=repair_feedback,
        schema_detail=schema_detail,
        dialect_guidance=dialect_hint,
    )
    
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            # Add error context for retries
            retry_prompt = prompt
            if attempt > 0 and last_error:
                retry_prompt = prompt + f"\n\nPREVIOUS ATTEMPT FAILED:\n{last_error}\n\nFix the errors and try again. Use ONLY tables and columns from the schema."
            
            payload = complete_json(retry_prompt)
            logger.debug("spec raw payload: %s", payload)
            spec = _spec_from_json(payload)
            logger.debug("spec attempt=%d intent=%s select=%d where=%d", 
                        attempt + 1, spec.intent_summary[:50] if spec.intent_summary else "", len(spec.select), len(spec.where))
            
            # Validate: ensure we have at least one select expression
            if not spec.select:
                # Check if LLM is saying "schema doesn't have what I need"
                schema_missing_signals = [
                    "does not contain",
                    "no relevant tables",
                    "not possible to construct",
                    "impossible to create",
                    "schema provided does not",
                ]
                response_text = str(payload).lower()
                is_schema_issue = any(signal in response_text for signal in schema_missing_signals)
                
                if is_schema_issue:
                    # LLM correctly identified that grounding gave wrong tables
                    logger.warning("LLM says schema is missing required tables: %s", payload)
                    raise GroundingError(
                        f"Schema missing required tables. LLM response: {payload.get('ambiguities', payload.get('assumptions', 'unknown'))}",
                        bad_tables=list(evidence.tables)
                    )
                
                last_error = f"Spec has no SELECT expressions. Raw response: {payload}"
                logger.warning("spec has no select expressions: %s", payload)
                continue
            
            # Validate: ensure we have from_tables
            if not spec.from_tables and evidence.tables:
                spec = Spec(
                    select=spec.select,
                    from_tables=evidence.tables[:1],
                    joins=spec.joins,
                    where=spec.where,
                    group_by=spec.group_by,
                    having=spec.having,
                    order_by=spec.order_by,
                    limit=spec.limit,
                    distinct=spec.distinct,
                    assumptions=spec.assumptions,
                    ambiguities=spec.ambiguities,
                    intent_summary=spec.intent_summary,
                )
            
            # STRICT validation using schema
            if schema is not None:
                # First check: question-table alignment
                alignment_error = _check_question_table_alignment(task.question, spec, schema)
                if alignment_error:
                    last_error = f"Table alignment error: {alignment_error}"
                    logger.warning("spec table alignment failed (attempt %d): %s", attempt + 1, alignment_error)
                    continue
                
                # Second check: spec should use tables/columns identified by grounding
                evidence_error = _check_spec_against_evidence(spec, evidence)
                if evidence_error:
                    last_error = f"Evidence mismatch: {evidence_error}"
                    logger.warning("spec doesn't match grounding (attempt %d): %s", attempt + 1, evidence_error)
                    continue
                
                # Normalize filter values by sampling actual data (e.g., 'French' → 'France')
                normalized_where = []
                filter_errors = []
                column_corrections = []  # Track if we found value in different column
                for f in spec.where:
                    result = _normalize_filter_value(
                        f.column, f.value, schema, db_path=task.db_path, llm=llm
                    )
                    if result.error:
                        filter_errors.append(result.error)
                        logger.warning("filter value mismatch: %s", result.error)
                    elif result.found_in_column:
                        # Value was found in a DIFFERENT column - correct the spec
                        column_corrections.append(
                            f"Value '{f.value}' found in {result.found_in_column} instead of {f.column}"
                        )
                        logger.warning("correcting filter column: %s → %s", f.column, result.found_in_column)
                        normalized_where.append(FilterSpec(
                            column=result.found_in_column,  # Use the correct column!
                            op=f.op,
                            value=result.value,
                            value_type=f.value_type,
                        ))
                        continue
                    elif result.value != f.value:
                        logger.info("normalized filter value: %s → %s", f.value, result.value)
                    
                    normalized_where.append(FilterSpec(
                        column=f.column,
                        op=f.op,
                        value=result.value,
                        value_type=f.value_type,
                    ))
                
                # Add column corrections to assumptions
                if column_corrections:
                    current_assumptions = list(spec.assumptions) if spec.assumptions else []
                    for correction in column_corrections:
                        current_assumptions.append(f"AUTO-CORRECTED: {correction}")
                    spec = Spec(
                        select=spec.select,
                        from_tables=spec.from_tables,
                        joins=spec.joins,
                        where=normalized_where,
                        group_by=spec.group_by,
                        having=spec.having,
                        order_by=spec.order_by,
                        limit=spec.limit,
                        distinct=spec.distinct,
                        assumptions=current_assumptions,
                        ambiguities=spec.ambiguities,
                        intent_summary=spec.intent_summary,
                    )
                    normalized_where = list(spec.where)  # Already updated
                
                # If we have filter value errors, retry with feedback (unless last attempt)
                if filter_errors:
                    if attempt < max_retries:
                        # Still have retries left - give LLM another chance with the feedback
                        last_error = "Filter value errors:\n- " + "\n- ".join(filter_errors)
                        logger.warning("spec has unmatched filter values (attempt %d), retrying", attempt + 1)
                        continue
                    else:
                        # Last attempt - proceed with warnings attached to the spec
                        logger.warning("filter values still unmatched after all retries, proceeding with warnings")
                        warning_assumptions = list(spec.assumptions) if spec.assumptions else []
                        for err in filter_errors:
                            warning_assumptions.append(f"WARNING: {err}")
                        spec = Spec(
                            select=spec.select,
                            from_tables=spec.from_tables,
                            joins=spec.joins,
                            where=normalized_where,
                            group_by=spec.group_by,
                            having=spec.having,
                            order_by=spec.order_by,
                            limit=spec.limit,
                            distinct=spec.distinct,
                            assumptions=warning_assumptions,
                            ambiguities=spec.ambiguities,
                            intent_summary=spec.intent_summary,
                        )
                
                if normalized_where != list(spec.where):
                    spec = Spec(
                        select=spec.select,
                        from_tables=spec.from_tables,
                        joins=spec.joins,
                        where=normalized_where,
                        group_by=spec.group_by,
                        having=spec.having,
                        order_by=spec.order_by,
                        limit=spec.limit,
                        distinct=spec.distinct,
                        assumptions=spec.assumptions,
                        ambiguities=spec.ambiguities,
                        intent_summary=spec.intent_summary,
                    )
                
                # Schema validation (with column samples for filter-format checks)
                schema_result = validate_spec_with_schema(
                    spec, schema, column_samples=evidence.column_samples,
                )

                if not schema_result.valid:
                    # Check for critical errors (missing tables/columns)
                    critical_errors = [e for e in schema_result.errors if e.category in ("table", "column")]

                    # Filter-format errors must also drive a retry: silently accepting
                    # an ISO-date literal against a YYYYMM string column produces SQL
                    # that returns zero rows.
                    format_errors = [
                        e for e in schema_result.errors
                        if e.category == "type" and (
                            "stores YYYYMM" in e.message
                            or "stores YYYYMMDD" in e.message
                            or "stores YYYY strings" in e.message
                            or "strftime expects" in e.message
                        )
                    ]

                    if critical_errors:
                        error_msgs = [e.message for e in critical_errors]
                        last_error = "Schema validation errors:\n- " + "\n- ".join(error_msgs)
                        logger.warning("spec validation failed (attempt %d): %s", attempt + 1, error_msgs)

                        # Try auto-repair
                        spec = _try_repair_spec(spec, schema_result, schema, evidence)

                        # Re-validate after repair
                        schema_result = validate_spec_with_schema(
                            spec, schema, column_samples=evidence.column_samples,
                        )
                        if not schema_result.valid:
                            critical_after_repair = [e for e in schema_result.errors if e.category in ("table", "column")]
                            if critical_after_repair:
                                # Still has critical errors - retry with LLM
                                continue
                    elif format_errors and attempt < max_retries:
                        # No table/column problems, but the filter literals don't match
                        # the column's stored format. Push the error back to the LLM.
                        error_msgs = [e.message for e in format_errors]
                        last_error = "Filter format errors:\n- " + "\n- ".join(error_msgs)
                        logger.warning(
                            "spec filter format mismatch (attempt %d): %s",
                            attempt + 1, error_msgs,
                        )
                        continue
                    
                    # Apply suggested joins for non-critical issues
                    if schema_result.suggested_joins:
                        logger.info("applying %d suggested joins", len(schema_result.suggested_joins))
                        spec = Spec(
                            select=spec.select,
                            from_tables=spec.from_tables,
                            joins=list(spec.joins) + list(schema_result.suggested_joins),
                            where=spec.where,
                            group_by=spec.group_by,
                            having=spec.having,
                            order_by=spec.order_by,
                            limit=spec.limit,
                            distinct=spec.distinct,
                            assumptions=spec.assumptions + ["Auto-added joins based on FK relationships"],
                            ambiguities=spec.ambiguities,
                            intent_summary=spec.intent_summary,
                        )
                else:
                    logger.debug("schema validation passed, grain: %s", schema_result.inferred_grain)
            else:
                # Fallback to heuristic grain validation
                spec, grain_result = auto_repair_spec(spec, llm=llm, max_attempts=2, registry=registry)
                if not grain_result.valid:
                    logger.warning("spec grain validation failed: %s", grain_result.errors)
                else:
                    logger.debug("spec grain: %s", grain_result.inferred_grain)

            validated_spec = spec

            # Auto-fix ID column to Name column when question asks for name
            spec = _fix_id_vs_name_columns(spec, task.question, schema)

            # Auto-fix: full name concatenation when requested
            spec = _fix_full_name_columns(spec, task.question, schema)
            
            # Auto-fix: AVG/SUM → pre-computed column (e.g., "the average" → Average column)
            spec = _fix_precomputed_column_vs_aggregation(spec, task.question, schema)
            
            # Auto-fix: remove aggregation from SELECT when only needed for ORDER BY
            spec = _fix_extra_aggregation_in_select(spec, task.question)
            
            # Auto-fix: correct join columns to match FK relationships
            spec = _fix_join_columns_via_fk(spec, schema)
            
            # Auto-fix: remove joins to tables not used in SELECT/WHERE/etc
            spec = _remove_unused_tables_from_joins(spec)
            
            # Auto-fix: remove SELECT columns not mentioned in question
            spec = _remove_unmentioned_select_columns(spec, task.question)
            
            # Auto-fix: "What is the X" questions should SELECT X
            spec = _fix_what_is_the_x_select(spec, task.question, schema)

            # Inference: entity-attribute pattern → DISTINCT
            # ("the X of Y" / "list X of Y" with a join through another table)
            if _infer_distinct(spec, evidence, schema, task.question):
                logger.info("inferred distinct=True (entity-attribute pattern)")
                spec = Spec(
                    select=spec.select,
                    from_tables=spec.from_tables,
                    joins=spec.joins,
                    where=spec.where,
                    group_by=spec.group_by,
                    having=spec.having,
                    order_by=spec.order_by,
                    limit=spec.limit,
                    distinct=True,
                    assumptions=spec.assumptions + ["Auto-inferred DISTINCT (entity-attribute pattern)"],
                    ambiguities=spec.ambiguities,
                    intent_summary=spec.intent_summary,
                )

            # Inference: explicit "rank ... by ..." question → RANK() window column
            rank_expr = _infer_window_rank(task.question, spec)
            if rank_expr is not None:
                logger.info("inferred RANK() window column: %s", rank_expr.column)
                spec = Spec(
                    select=list(spec.select) + [rank_expr],
                    from_tables=spec.from_tables,
                    joins=spec.joins,
                    where=spec.where,
                    group_by=spec.group_by,
                    having=spec.having,
                    order_by=spec.order_by,
                    limit=spec.limit,
                    distinct=spec.distinct,
                    assumptions=spec.assumptions + ["Auto-inferred RANK() window column"],
                    ambiguities=spec.ambiguities,
                    intent_summary=spec.intent_summary,
                )

            # Auto-add DISTINCT when joining through junction tables without aggregation
            if _should_add_distinct(spec, schema):
                logger.info("auto-adding DISTINCT (junction table join detected)")
                spec = Spec(
                    select=spec.select,
                    from_tables=spec.from_tables,
                    joins=spec.joins,
                    where=spec.where,
                    group_by=spec.group_by,
                    having=spec.having,
                    order_by=spec.order_by,
                    limit=spec.limit,
                    distinct=True,
                    assumptions=spec.assumptions + ["Auto-added DISTINCT due to junction table join"],
                    ambiguities=spec.ambiguities,
                    intent_summary=spec.intent_summary,
                )

            if schema is not None:
                final_validation = validate_spec_with_schema(
                    spec, schema, column_samples=evidence.column_samples,
                )
                if not final_validation.valid:
                    logger.warning(
                        "post-fix spec validation failed; reverting to last validated spec: %s",
                        [error.message for error in final_validation.errors[:3]],
                    )
                    spec = validated_spec

            return spec
            
        except GroundingError:
            # Let grounding errors propagate - orchestrator will re-ground
            raise
        except Exception as exc:
            last_error = str(exc)
            logger.warning("spec generation failed (attempt %d): %s", attempt + 1, exc)
            continue
    
    # All retries exhausted. Do NOT emit a heuristic placeholder spec —
    # that produces phantom columns (e.g. ORDER BY value) that pollute the
    # candidate pool. Signal alignment failure so the orchestrator can route
    # to a direct-generation fallback path.
    logger.warning(
        "spec generation failed after %d attempts; signalling alignment failure (last_error=%s)",
        max_retries + 1,
        last_error,
    )
    raise SpecAlignmentError(
        f"spec/accord builder failed to align with schema after {max_retries + 1} attempts",
        attempts=max_retries + 1,
        last_error=last_error,
    )
