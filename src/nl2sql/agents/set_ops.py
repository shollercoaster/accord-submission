"""Specialized agent for set operation queries (INTERSECT, EXCEPT, UNION).

Handles patterns like:
- "Countries with singers older than 40 AND younger than 30" → INTERSECT
- "Stadiums with concerts in both 2014 and 2015" → INTERSECT
- "Students in A but not in B" → EXCEPT
"""
from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

from ..contracts import Evidence, Spec, Task, SelectExpr

if TYPE_CHECKING:
    from ..llm import LLMClient
    from ..schema_types import SchemaGraph
    from ..model_registry import ModelRegistry

logger = logging.getLogger("nl2sql")


_SET_OPS_PROMPT = """\
You are an expert at SQL set operations. Convert this question into a SQL specification using INTERSECT, EXCEPT, or UNION.

The question requires comparing two sets of results. Use set operations - do NOT try to do this with GROUP BY HAVING or complex JOINs.

DATABASE SCHEMA:
{schema_detail}

QUESTION: {question}

SET OPERATION RULES:
1. "X that are BOTH A AND B" → INTERSECT (find rows in both result sets)
2. "X in A but NOT in B" → EXCEPT (subtract second set from first)  
3. "X that are A OR B" → UNION (combine both sets)
4. Each side of the set operation should be a complete SELECT statement
5. Both SELECT statements must have the same columns in the same order

OUTPUT FORMAT - Return JSON:
{{
  "intent_summary": "what we're finding using set operations",
  "set_operation": "INTERSECT or EXCEPT or UNION",
  "left_query": {{
    "select_columns": ["columns to select"],
    "from_table": "main table",
    "joins": ["JOIN clauses if needed"],
    "where_condition": "filter for left side"
  }},
  "right_query": {{
    "select_columns": ["same columns as left"],
    "from_table": "main table", 
    "joins": ["JOIN clauses if needed"],
    "where_condition": "filter for right side"
  }}
}}

GENERIC EXAMPLES (schema-agnostic):
1) INTERSECT
{{
  "set_operation": "INTERSECT",
  "left_query": {{
    "select_columns": ["entity_id"],
    "from_table": "events",
    "where_condition": "flag_a = 1"
  }},
  "right_query": {{
    "select_columns": ["entity_id"],
    "from_table": "events",
    "where_condition": "flag_b = 1"
  }}
}}

2) EXCEPT
{{
  "set_operation": "EXCEPT",
  "left_query": {{
    "select_columns": ["entity_id"],
    "from_table": "events",
    "where_condition": "period = 'current'"
  }},
  "right_query": {{
    "select_columns": ["entity_id"],
    "from_table": "events",
    "where_condition": "period = 'previous'"
  }}
}}

Use schema-native table and column names from the provided schema.
Do not copy any fixed table names or domain-specific examples.

Return JSON only.
"""


def _build_schema_for_set_ops(schema: "SchemaGraph", evidence: Evidence) -> str:
    """Build compact schema for set ops prompt."""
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
    
    if schema.foreign_keys:
        lines.append("\nRelationships:")
        for fk in schema.foreign_keys:
            if fk.from_table.lower() in [t.lower() for t in tables_to_show]:
                lines.append(f"  {fk.from_table}.{fk.from_column} → {fk.to_table}.{fk.to_column}")
    
    return "\n".join(lines)


def _build_query_sql(query: dict) -> str:
    """Build SQL for one side of the set operation."""
    parts = []
    
    # SELECT
    cols = query.get("select_columns", ["*"])
    parts.append(f"SELECT {', '.join(cols)}")
    
    # FROM
    from_table = query.get("from_table", "")
    parts.append(f"FROM {from_table}")
    
    # JOINs
    for join in query.get("joins", []):
        parts.append(join)
    
    # WHERE
    where = query.get("where_condition", "")
    if where:
        parts.append(f"WHERE {where}")
    
    return " ".join(parts)


def _parse_set_ops_response(response: dict) -> str:
    """Convert set ops agent response to SQL string."""
    set_op = response.get("set_operation", "INTERSECT")
    left = response.get("left_query", {})
    right = response.get("right_query", {})
    
    left_sql = _build_query_sql(left)
    right_sql = _build_query_sql(right)
    
    return f"{left_sql} {set_op} {right_sql}"


def _response_to_spec(response: dict) -> Spec:
    """Convert set ops response to a minimal Spec that carries the SQL."""
    # For set operations, we generate SQL directly rather than going through spec
    # We'll store the SQL in the intent_summary and use a special marker
    sql = _parse_set_ops_response(response)
    
    # Return a spec with the pre-built SQL in assumptions
    # The generator will detect this and use the SQL directly
    return Spec(
        select=[SelectExpr(column="*")],  # Placeholder
        from_tables=[],
        joins=[],
        where=[],
        group_by=[],
        having=[],
        order_by=[],
        limit=None,
        distinct=False,
        assumptions=[f"__SET_OPS_SQL__:{sql}"],
        ambiguities=[],
        intent_summary=response.get("intent_summary", ""),
    )


def build_set_ops_spec(
    task: Task,
    evidence: Evidence,
    schema: "SchemaGraph",
    llm: Optional["LLMClient"] = None,
    registry: Optional["ModelRegistry"] = None,
) -> Spec:
    """Build a spec for a set operation query using specialized prompt."""
    # Get LLM
    complete_json = None
    if registry is not None:
        from ..model_registry import ModelRole
        provider = registry.get_with_fallback(ModelRole.REASONER)
        complete_json = provider.complete_json
    elif llm is not None:
        complete_json = llm.complete_json
    
    if complete_json is None:
        logger.warning("set-ops agent: no LLM available, falling back")
        raise ValueError("Set-ops agent requires LLM")
    
    schema_detail = _build_schema_for_set_ops(schema, evidence)
    prompt = _SET_OPS_PROMPT.format(
        schema_detail=schema_detail,
        question=task.question,
    )
    
    try:
        response = complete_json(prompt)
        spec = _response_to_spec(response)
        logger.info("set-ops agent: generated %s query", response.get("set_operation", "SET"))
        return spec
    except Exception as e:
        logger.warning("set-ops agent failed: %s", e)
        raise


def extract_set_ops_sql(spec: Spec) -> Optional[str]:
    """Extract pre-built SQL from a set-ops spec if present."""
    for assumption in spec.assumptions:
        if assumption.startswith("__SET_OPS_SQL__:"):
            return assumption.replace("__SET_OPS_SQL__:", "")
    return None
