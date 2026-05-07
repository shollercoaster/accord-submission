"""CTE (Common Table Expression) builder and query decomposition.

This module provides utilities for:
1. Building complex queries using CTEs for clarity
2. Decomposing complex specs into CTE chains
3. Rendering CTE-based queries across dialects
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from .contracts import (
    CTESpec,
    FilterSpec,
    SelectExpr,
    Spec,
)


@dataclass
class CTEChain:
    """A chain of CTEs leading to a final query.
    
    CTEs are ordered - later CTEs can reference earlier ones.
    The final_spec is the main query that uses the CTEs.
    """
    ctes: List[CTESpec] = field(default_factory=list)
    final_spec: Optional[Spec] = None
    
    def add_cte(self, name: str, spec: Optional[Spec] = None, 
                raw_sql: Optional[str] = None, 
                columns: Optional[List[str]] = None) -> "CTEChain":
        """Add a CTE to the chain."""
        cte = CTESpec(
            name=name,
            spec=spec,
            raw_sql=raw_sql,
            columns=columns or [],
        )
        self.ctes.append(cte)
        return self
    
    def set_final(self, spec: Spec) -> "CTEChain":
        """Set the final query that uses the CTEs."""
        self.final_spec = spec
        return self
    
    def render(self, dialect: str = "sqlite") -> str:
        """Render the full query with CTEs."""
        if not self.ctes:
            if self.final_spec:
                return _render_spec(self.final_spec, dialect)
            return ""
        
        # Check for recursive CTEs
        has_recursive = any(cte.recursive for cte in self.ctes)
        with_keyword = "WITH RECURSIVE" if has_recursive else "WITH"
        
        cte_parts = []
        for cte in self.ctes:
            cte_sql = _render_cte(cte, dialect)
            cte_parts.append(cte_sql)
        
        ctes_sql = f"{with_keyword} " + ",\n".join(cte_parts)
        
        if self.final_spec:
            final_sql = _render_spec(self.final_spec, dialect)
            return f"{ctes_sql}\n{final_sql}"
        
        return ctes_sql


def _render_cte(cte: CTESpec, dialect: str) -> str:
    """Render a single CTE definition."""
    # Column list
    col_list = f"({', '.join(cte.columns)})" if cte.columns else ""
    
    # Materialization hint (PostgreSQL 12+)
    mat_hint = ""
    if cte.materialized is not None and dialect in ("postgresql", "postgres"):
        mat_hint = " MATERIALIZED" if cte.materialized else " NOT MATERIALIZED"
    
    # Body
    if cte.raw_sql:
        body = cte.raw_sql
    elif cte.spec:
        body = _render_spec(cte.spec, dialect)
    else:
        body = "SELECT 1"  # Fallback
    
    return f"{cte.name}{col_list} AS{mat_hint} (\n  {body}\n)"


def _render_spec(spec: Spec, dialect: str) -> str:
    """Render a Spec to SQL (simplified version for CTE context)."""
    parts = []
    
    # SELECT
    if not spec.select:
        select_str = "*"
    else:
        select_exprs = []
        for e in spec.select:
            expr = e.column
            if e.aggregation:
                if e.aggregation == "COUNT_DISTINCT":
                    expr = f"COUNT(DISTINCT {e.column})"
                else:
                    expr = f"{e.aggregation}({e.column})"
            if e.alias:
                expr += f" AS {e.alias}"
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
    for j in spec.joins:
        parts.append(f"{j.join_type} JOIN {j.table} ON {j.on_left} = {j.on_right}")
    
    # WHERE
    if spec.where:
        where_parts = []
        for f in spec.where:
            if f.op.upper() in ("IS NULL", "IS NOT NULL"):
                where_parts.append(f"{f.column} {f.op}")
            elif f.value_type == "literal":
                if f.value.replace(".", "").replace("-", "").isdigit():
                    where_parts.append(f"{f.column} {f.op} {f.value}")
                elif f.value.startswith("("):
                    where_parts.append(f"{f.column} {f.op} {f.value}")
                else:
                    where_parts.append(f"{f.column} {f.op} '{f.value}'")
            else:
                where_parts.append(f"{f.column} {f.op} {f.value}")
        parts.append(f"WHERE {' AND '.join(where_parts)}")
    
    # GROUP BY
    if spec.group_by:
        parts.append(f"GROUP BY {', '.join(spec.group_by)}")
    
    # HAVING
    if spec.having:
        having_parts = [f"{f.column} {f.op} {f.value}" for f in spec.having]
        parts.append(f"HAVING {' AND '.join(having_parts)}")
    
    # ORDER BY
    if spec.order_by:
        order_parts = []
        for o in spec.order_by:
            expr = f"{o.column} {o.direction}"
            if o.nulls:
                expr += f" NULLS {o.nulls}"
            order_parts.append(expr)
        parts.append(f"ORDER BY {', '.join(order_parts)}")
    
    # LIMIT
    if spec.limit is not None:
        parts.append(f"LIMIT {spec.limit}")
    
    return " ".join(parts)


class QueryDecomposer:
    """Decomposes complex queries into CTE chains.
    
    Identifies patterns that benefit from CTE decomposition:
    1. Nested aggregations (aggregate of aggregates)
    2. Window functions with subsequent filtering
    3. Multiple references to the same subquery
    4. Complex joins that can be pre-filtered
    """
    
    def __init__(self, dialect: str = "sqlite"):
        self.dialect = dialect
        self._cte_counter = 0
    
    def _next_cte_name(self, prefix: str = "cte") -> str:
        """Generate unique CTE name."""
        self._cte_counter += 1
        return f"{prefix}_{self._cte_counter}"
    
    def decompose(self, spec: Spec) -> CTEChain:
        """Decompose a spec into a CTE chain if beneficial."""
        chain = CTEChain()
        
        # Check for patterns that benefit from CTEs
        if self._needs_ranked_cte(spec):
            chain = self._extract_ranking_cte(spec)
        elif self._needs_aggregation_cte(spec):
            chain = self._extract_aggregation_cte(spec)
        else:
            # No decomposition needed
            chain.set_final(spec)
        
        return chain
    
    def _needs_ranked_cte(self, spec: Spec) -> bool:
        """Check if spec needs a ranking CTE (TopN per group pattern)."""
        # Look for LIMIT with GROUP BY - often indicates TopN per group
        # This is a heuristic; real detection would analyze the spec more deeply
        return False  # TODO: implement pattern detection
    
    def _needs_aggregation_cte(self, spec: Spec) -> bool:
        """Check if spec has nested aggregations."""
        # Look for aggregation of aggregated values
        return False  # TODO: implement pattern detection
    
    def _extract_ranking_cte(self, spec: Spec) -> CTEChain:
        """Extract ranking into a CTE."""
        chain = CTEChain()
        # TODO: implement
        chain.set_final(spec)
        return chain
    
    def _extract_aggregation_cte(self, spec: Spec) -> CTEChain:
        """Extract aggregation into a CTE."""
        chain = CTEChain()
        # TODO: implement
        chain.set_final(spec)
        return chain


# Common CTE patterns as templates

def top_n_per_group_cte(
    table: str,
    select_cols: List[str],
    partition_col: str,
    order_col: str,
    n: int,
    descending: bool = True,
    cte_name: str = "ranked",
) -> CTEChain:
    """Build a TopN per group query using CTEs.
    
    Pattern:
        WITH ranked AS (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY partition_col ORDER BY order_col) AS rn
            FROM table
        )
        SELECT select_cols FROM ranked WHERE rn <= n
    """
    direction = "DESC" if descending else "ASC"
    
    # The ranking CTE
    ranking_sql = (
        f"SELECT *, ROW_NUMBER() OVER (PARTITION BY {partition_col} "
        f"ORDER BY {order_col} {direction}) AS _rn FROM {table}"
    )
    
    chain = CTEChain()
    chain.add_cte(cte_name, raw_sql=ranking_sql)
    
    # Final query
    final = Spec(
        select=[SelectExpr(column=c) for c in select_cols],
        from_tables=[cte_name],
        where=[FilterSpec(column="_rn", op="<=", value=str(n))],
    )
    chain.set_final(final)
    
    return chain


def running_total_cte(
    table: str,
    partition_col: str,
    order_col: str,
    sum_col: str,
    cte_name: str = "with_running_total",
) -> CTEChain:
    """Build a running total query using window functions.
    
    Pattern:
        SELECT *, SUM(sum_col) OVER (PARTITION BY partition_col ORDER BY order_col) AS running_total
        FROM table
    """
    sql = (
        f"SELECT *, SUM({sum_col}) OVER (PARTITION BY {partition_col} "
        f"ORDER BY {order_col}) AS running_total FROM {table}"
    )
    
    chain = CTEChain()
    chain.add_cte(cte_name, raw_sql=sql)
    chain.set_final(Spec(
        select=[SelectExpr(column="*")],
        from_tables=[cte_name],
    ))
    
    return chain


def deduplicate_cte(
    table: str,
    partition_cols: List[str],
    order_col: str,
    keep: str = "first",  # "first" or "last"
    cte_name: str = "deduped",
) -> CTEChain:
    """Remove duplicates keeping first or last per partition.
    
    Pattern:
        WITH numbered AS (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY cols ORDER BY order_col) AS rn
            FROM table
        )
        SELECT * FROM numbered WHERE rn = 1
    """
    direction = "ASC" if keep == "first" else "DESC"
    partition = ", ".join(partition_cols)
    
    sql = (
        f"SELECT *, ROW_NUMBER() OVER (PARTITION BY {partition} "
        f"ORDER BY {order_col} {direction}) AS _rn FROM {table}"
    )
    
    chain = CTEChain()
    chain.add_cte("numbered", raw_sql=sql)
    chain.set_final(Spec(
        select=[SelectExpr(column="*")],
        from_tables=["numbered"],
        where=[FilterSpec(column="_rn", op="=", value="1")],
    ))
    
    return chain


def pivot_cte(
    table: str,
    row_col: str,
    pivot_col: str,
    value_col: str,
    pivot_values: List[str],
    agg_func: str = "SUM",
    cte_name: str = "pivoted",
) -> CTEChain:
    """Pivot rows to columns.
    
    Pattern:
        SELECT row_col,
               SUM(CASE WHEN pivot_col = 'A' THEN value_col END) AS A,
               ...
        FROM table
        GROUP BY row_col
    """
    case_exprs = []
    for val in pivot_values:
        safe_alias = re.sub(r'[^a-zA-Z0-9_]', '_', val)
        case_exprs.append(
            f"{agg_func}(CASE WHEN {pivot_col} = '{val}' THEN {value_col} END) AS {safe_alias}"
        )
    
    sql = f"SELECT {row_col}, {', '.join(case_exprs)} FROM {table} GROUP BY {row_col}"
    
    chain = CTEChain()
    chain.add_cte(cte_name, raw_sql=sql)
    chain.set_final(Spec(
        select=[SelectExpr(column="*")],
        from_tables=[cte_name],
    ))
    
    return chain


def compare_periods_cte(
    table: str,
    time_col: str,
    value_col: str,
    group_cols: List[str],
    current_period: str,
    previous_period: str,
    cte_prefix: str = "period",
) -> CTEChain:
    """Compare metrics between two time periods.
    
    Pattern:
        WITH current AS (
            SELECT group_cols, SUM(value_col) AS value
            FROM table WHERE time_col = current_period
            GROUP BY group_cols
        ),
        previous AS (
            SELECT group_cols, SUM(value_col) AS value
            FROM table WHERE time_col = previous_period
            GROUP BY group_cols
        )
        SELECT c.*, p.value AS prev_value, 
               c.value - p.value AS diff
        FROM current c LEFT JOIN previous p ON ...
    """
    group_list = ", ".join(group_cols)
    
    current_sql = (
        f"SELECT {group_list}, SUM({value_col}) AS value "
        f"FROM {table} WHERE {time_col} = '{current_period}' GROUP BY {group_list}"
    )
    
    previous_sql = (
        f"SELECT {group_list}, SUM({value_col}) AS value "
        f"FROM {table} WHERE {time_col} = '{previous_period}' GROUP BY {group_list}"
    )
    
    # Build join condition
    join_conds = [f"c.{col} = p.{col}" for col in group_cols]
    join_on = " AND ".join(join_conds)
    
    final_sql = (
        f"SELECT c.*, p.value AS prev_value, c.value - COALESCE(p.value, 0) AS diff "
        f"FROM current_period c LEFT JOIN previous_period p ON {join_on}"
    )
    
    chain = CTEChain()
    chain.add_cte("current_period", raw_sql=current_sql)
    chain.add_cte("previous_period", raw_sql=previous_sql)
    chain.add_cte("comparison", raw_sql=final_sql)
    chain.set_final(Spec(
        select=[SelectExpr(column="*")],
        from_tables=["comparison"],
    ))
    
    return chain
