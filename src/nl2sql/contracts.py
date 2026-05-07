from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class Task:
    task_id: str
    question: str
    db_id: str
    dialect: str
    db_path: Optional[str] = None
    gold_sql: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InteractTask:
    task_id: str
    question: str
    db_id: str
    dialect: str
    mode: str
    history: Sequence[str] = ()
    db_path: Optional[str] = None
    gold_sql: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RequestedOutput:
    name: str
    semantic_role: str
    type_hint: Optional[str] = None


@dataclass(frozen=True)
class SelectExpr:
    """A single SELECT expression with optional aggregation."""
    column: str                          # "singer.name", "*", "age"
    aggregation: Optional[str] = None    # "COUNT", "SUM", "AVG", "MIN", "MAX", "COUNT_DISTINCT"
    alias: Optional[str] = None          # output column name
    distinct: bool = False               # SELECT DISTINCT


@dataclass(frozen=True)
class JoinSpec:
    """Explicit join specification."""
    table: str                           # table to join
    join_type: str = "INNER"             # "INNER", "LEFT", "RIGHT", "FULL"
    on_left: str = ""                    # left side of ON: "singer.stadium_id"
    on_right: str = ""                   # right side of ON: "stadium.id"


@dataclass(frozen=True)
class FilterSpec:
    column: str                          # "singer.country", "age"
    op: str                              # "=", "!=", ">", "<", ">=", "<=", "LIKE", "IN", "IS NULL", "IS NOT NULL", "BETWEEN"
    value: str                           # "France", "25", "('USA', 'UK')"
    value_type: str = "literal"          # "literal", "column", "subquery"


@dataclass(frozen=True)
class OrderSpec:
    column: str
    direction: str = "ASC"               # "ASC", "DESC"
    nulls: Optional[str] = None          # "FIRST", "LAST"


@dataclass(frozen=True)
class Ambiguity:
    issue: str
    resolution: str = ""                 # how it was resolved


@dataclass(frozen=True)
class PivotSpec:
    """Pivot aggregation specification.

    Describes a pivot operation that transposes row values into columns,
    applying an aggregate function to produce the cell values.

    Example: "total revenue per product by quarter" might use
        value_column="revenue", pivot_column="quarter", pivot_values=["Q1", "Q2"],
        agg_function="SUM".
    """
    value_column: str                    # column whose values are aggregated
    pivot_column: str                    # column whose distinct values become output columns
    pivot_values: List[str] = field(default_factory=list)
    agg_function: str = "SUM"           # aggregation applied per cell ("SUM", "COUNT", "AVG", …)


@dataclass(frozen=True)
class Spec:
    """Rich query specification - should be sufficient to generate SQL without the original question."""

    # Core SELECT structure
    select: List[SelectExpr] = field(default_factory=list)
    from_tables: List[str] = field(default_factory=list)
    joins: List[JoinSpec] = field(default_factory=list)
    where: List[FilterSpec] = field(default_factory=list)
    group_by: List[str] = field(default_factory=list)
    having: List[FilterSpec] = field(default_factory=list)
    order_by: List[OrderSpec] = field(default_factory=list)
    limit: Optional[int] = None
    offset: Optional[int] = None
    distinct: bool = False

    # For complex queries: CTEs / subqueries
    ctes: List["CTESpec"] = field(default_factory=list)

    # Pivot aggregation (row-to-column transposition)
    pivot: Optional["PivotSpec"] = None

    # Semantic annotations (populated by validators)
    grain_entities: List[str] = field(default_factory=list)    # e.g., ["SINGER", "STADIUM"]
    time_column: Optional[str] = None                          # e.g., "order_date"
    time_granularity: Optional[str] = None                     # e.g., "DATE", "MONTH"

    # Disambiguation and assumptions
    assumptions: List[str] = field(default_factory=list)
    ambiguities: List[Ambiguity] = field(default_factory=list)

    # Natural language summary (for debugging/logging)
    intent_summary: str = ""


@dataclass(frozen=True)
class CTESpec:
    """Common Table Expression specification.
    
    A CTE can be defined by either:
    - A nested Spec (structured, for programmatic construction)
    - Raw SQL (for complex cases or imported CTEs)
    
    CTEs can reference previous CTEs in the chain.
    """
    name: str                            # CTE name (e.g., "ranked_sales")
    spec: Optional["Spec"] = None        # The query spec for this CTE
    raw_sql: Optional[str] = None        # Alternative: raw SQL for complex CTEs
    columns: List[str] = field(default_factory=list)  # Optional: explicit column list
    materialized: Optional[bool] = None  # Hint: MATERIALIZED / NOT MATERIALIZED (Postgres)
    recursive: bool = False              # Is this a recursive CTE?


@dataclass(frozen=True)
class SubquerySpec:
    """Subquery specification for use in FROM, WHERE, or SELECT.
    
    Examples:
    - Scalar subquery: (SELECT MAX(price) FROM products)
    - Table subquery: (SELECT * FROM orders WHERE amount > 100) AS big_orders
    - Correlated: WHERE price > (SELECT AVG(price) FROM products WHERE category = p.category)
    """
    spec: "Spec"                         # The subquery
    alias: Optional[str] = None          # Alias for table subqueries
    is_correlated: bool = False          # References outer query?
    correlation_columns: List[str] = field(default_factory=list)  # Outer columns referenced


# Legacy compat - will remove after migration
@dataclass(frozen=True)
class LegacySpec:
    task_type: str
    requested_outputs: List[RequestedOutput] = field(default_factory=list)
    filters: List["LegacyFilterSpec"] = field(default_factory=list)
    group_by: List[str] = field(default_factory=list)
    order_by: List["LegacyOrderSpec"] = field(default_factory=list)
    limit: Optional[int] = None
    joins_expected: Optional[bool] = None
    must_use_tables: List[str] = field(default_factory=list)
    must_not_use_tables: List[str] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    ambiguities: List[Ambiguity] = field(default_factory=list)


@dataclass(frozen=True)
class LegacyFilterSpec:
    field_hint: str
    op: str
    value_hint: str
    time_zone: Optional[str] = None


@dataclass(frozen=True)
class LegacyOrderSpec:
    field_hint: str
    direction: str


@dataclass(frozen=True)
class Evidence:
    tables: List[str] = field(default_factory=list)
    columns: List[str] = field(default_factory=list)
    values: List[str] = field(default_factory=list)
    join_paths: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    # Per-column sample values keyed by qualified "table.column".
    # Populated by the grounding agent so downstream agents (spec builder,
    # validators) can see the actual literal format of stored values.
    column_samples: Dict[str, List[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    steps: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExecResult:
    status: str
    error: Optional[str] = None
    row_count: Optional[int] = None
    columns: List[str] = field(default_factory=list)
    sample_rows: List[List[str]] = field(default_factory=list)


@dataclass(frozen=True)
class VerifierReport:
    alignment_score: float
    issues: List[str] = field(default_factory=list)
    suggested_fixes: List[str] = field(default_factory=list)


@dataclass
class Candidate:
    candidate_id: str
    sql: str
    plan: Optional[str] = None
    exec_result: Optional[ExecResult] = None
    verifier: Optional[VerifierReport] = None
    score: float = 0.0


@dataclass(frozen=True)
class RepairResult:
    """Result of a repair attempt.

    When the error stems from a syntax/runtime issue the repair agent produces
    a fixed ``candidate``. When the repair model detects an intent-level
    problem, it returns a short ``intent_issue`` cue so the orchestrator can
    rebuild and re-validate a revised accord before generating fresh SQL.
    """
    candidate: "Candidate"
    revised_spec: Optional["Spec"] = None
    intent_issue: Optional[str] = None


@dataclass(frozen=True)
class Decision:
    final_candidate_id: Optional[str]
    confidence: float
    stop_reason: str


@dataclass(frozen=True)
class Solution:
    task_id: str
    candidate: Candidate
    decision: Decision
    spec: Optional[Spec] = None
    interaction_log: List[str] = field(default_factory=list)
