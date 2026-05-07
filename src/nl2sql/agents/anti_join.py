"""Specialized agent for anti-join / exclusion queries.

Handles patterns like:
- "Students who do NOT have cats"
- "Products without any orders"  
- "Employees who never had a raise"

Uses NOT IN / NOT EXISTS / EXCEPT patterns instead of LEFT JOIN WHERE NULL.
"""
from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

from ..contracts import Evidence, Spec, Task, SelectExpr, FilterSpec

if TYPE_CHECKING:
    from ..llm import LLMClient
    from ..schema_types import SchemaGraph
    from ..model_registry import ModelRegistry

logger = logging.getLogger("nl2sql")


_ANTI_JOIN_PROMPT = """\
You are an expert at SQL exclusion queries. Convert this question into a SQL specification.

The question asks for entities that do NOT have a certain relationship or property.
Use NOT IN or NOT EXISTS patterns - do NOT use LEFT JOIN WHERE NULL.

DATABASE SCHEMA:
{schema_detail}

QUESTION: {question}

EXCLUSION PATTERN RULES:
1. "X that do NOT have Y" -> build exclusion with NOT IN or NOT EXISTS
2. "X without Y" -> same exclusion pattern
3. "X except those with Y" -> use EXCEPT or exclusion subquery
4. Always identify: (a) what to select, (b) what to exclude, (c) the linking table/column

OUTPUT FORMAT - Return JSON:
{{
  "intent_summary": "what we're selecting and what we're excluding",
  "main_entity": "table we're selecting FROM",
  "main_select_columns": ["columns to return"],
  "exclusion_subquery": {{
    "description": "what the subquery finds (entities TO EXCLUDE)",
    "from_table": "table in subquery",
    "joins": ["any joins needed in subquery"],
    "where_condition": "filter for exclusion (e.g., pettype = 'cat')",
    "select_column": "column to match against main entity (e.g., StuID)"
  }},
  "not_in_column": "main entity column to check against subquery",
  "additional_where": ["any other filters on main query"],
  "distinct": true or false
}}

GENERIC EXAMPLE (schema-agnostic):
Question intent: "Find entities in A that do not have related rows in B with condition C"
{{
  "main_entity": "table_a",
  "main_select_columns": ["table_a.name"],
  "exclusion_subquery": {{
    "from_table": "bridge_or_child",
    "joins": ["JOIN table_b ON bridge_or_child.b_id = table_b.id"],
    "where_condition": "table_b.status = 'target'",
    "select_column": "bridge_or_child.a_id"
  }},
  "not_in_column": "table_a.id"
}}

Use schema-native table and column names from the provided schema.
Do not copy any fixed table names or domain-specific examples.

Return JSON only.
"""


def _build_schema_for_anti_join(schema: SchemaGraph, evidence: Evidence) -> str:
    """Build compact schema for anti-join prompt."""
    lines = []
    tables_to_show = evidence.tables if evidence.tables else list(schema.tables.keys())
    
    for table_name in tables_to_show:
        table = schema.get_table(table_name)
        if not table:
            for name in schema.tables:
                if name.lower() == table_name.lower():
                    table = schema.get_table(name)
                    break
        if table:
            cols = ", ".join(table.columns.keys())
            pk = f" [PK: {', '.join(table.primary_key)}]" if table.primary_key else ""
            lines.append(f"{table.name}{pk}: {cols}")
    
    # Show FKs
    if schema.foreign_keys:
        lines.append("\nRelationships:")
        for fk in schema.foreign_keys:
            if fk.from_table.lower() in [t.lower() for t in tables_to_show]:
                lines.append(f"  {fk.from_table}.{fk.from_column} → {fk.to_table}.{fk.to_column}")
    
    return "\n".join(lines)


def _parse_anti_join_response(response: dict, schema: SchemaGraph) -> Spec:
    """Convert anti-join agent response to a Spec."""
    main_entity = response.get("main_entity", "")
    main_cols = response.get("main_select_columns", [])
    exclusion = response.get("exclusion_subquery", {})
    not_in_col = response.get("not_in_column", "")
    additional_where = response.get("additional_where", [])
    distinct = response.get("distinct", False)
    
    # Build select expressions
    select = [SelectExpr(column=col) for col in main_cols]
    if not select:
        select = [SelectExpr(column="*")]
    
    # Build NOT IN subquery as a value
    subquery_parts = []
    subquery_parts.append(f"SELECT {exclusion.get('select_column', 'id')}")
    subquery_parts.append(f"FROM {exclusion.get('from_table', '')}")
    for join in exclusion.get("joins", []):
        subquery_parts.append(join)
    if exclusion.get("where_condition"):
        subquery_parts.append(f"WHERE {exclusion['where_condition']}")
    
    subquery_sql = " ".join(subquery_parts)
    
    # Build the NOT IN filter
    where = [FilterSpec(
        column=not_in_col,
        op="NOT IN",
        value=f"({subquery_sql})",
        value_type="subquery",
    )]
    
    # Add any additional filters
    for w in additional_where:
        if isinstance(w, dict):
            where.append(FilterSpec(
                column=w.get("column", ""),
                op=w.get("op", "="),
                value=w.get("value", ""),
                value_type="literal",
            ))
    
    return Spec(
        select=select,
        from_tables=[main_entity] if main_entity else [],
        joins=[],  # No joins needed - using NOT IN
        where=where,
        group_by=[],
        having=[],
        order_by=[],
        limit=None,
        distinct=distinct,
        assumptions=[],
        ambiguities=[],
        intent_summary=response.get("intent_summary", ""),
    )


def build_anti_join_spec(
    task: Task,
    evidence: Evidence,
    schema: SchemaGraph,
    llm: Optional["LLMClient"] = None,
    registry: Optional["ModelRegistry"] = None,
) -> Spec:
    """Build a spec for an anti-join query using specialized prompt.
    
    This agent handles exclusion patterns like "X that do NOT have Y".
    """
    # Get LLM
    complete_json = None
    if registry is not None:
        from ..model_registry import ModelRole
        provider = registry.get_with_fallback(ModelRole.REASONER)
        complete_json = provider.complete_json
    elif llm is not None:
        complete_json = llm.complete_json
    
    if complete_json is None:
        logger.warning("anti-join agent: no LLM available, falling back")
        raise ValueError("Anti-join agent requires LLM")
    
    schema_detail = _build_schema_for_anti_join(schema, evidence)
    prompt = _ANTI_JOIN_PROMPT.format(
        schema_detail=schema_detail,
        question=task.question,
    )
    
    try:
        response = complete_json(prompt)
        spec = _parse_anti_join_response(response, schema)
        logger.info("anti-join agent: generated spec with NOT IN pattern")
        return spec
    except Exception as e:
        logger.warning("anti-join agent failed: %s", e)
        raise
