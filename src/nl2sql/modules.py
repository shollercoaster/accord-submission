"""Predefined SQL modules - reusable query patterns.

Modules are composable building blocks that encapsulate common SQL patterns.
Instead of generating raw SQL, agents can compose these modules to build queries.

Each module:
- Has a clear semantic meaning
- Declares required capabilities (e.g., WINDOW_FUNCTIONS)
- Can be rendered to SQL for any supported dialect
- Can be composed with other modules
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List, Optional, Set


class SQLCapability(Enum):
    """SQL features that may not be available in all backends."""
    WINDOW_FUNCTIONS = auto()      # ROW_NUMBER, RANK, etc.
    CTE = auto()                   # WITH ... AS
    QUALIFY = auto()               # Snowflake/BigQuery QUALIFY clause
    LATERAL_JOIN = auto()          # LATERAL / CROSS APPLY
    ARRAY_AGG = auto()             # ARRAY_AGG, STRING_AGG
    JSON_FUNCTIONS = auto()        # JSON_EXTRACT, etc.
    PIVOT = auto()                 # Native PIVOT operator
    EXCEPT_INTERSECT = auto()      # EXCEPT, INTERSECT
    FULL_OUTER_JOIN = auto()       # FULL OUTER JOIN
    NULLS_FIRST_LAST = auto()      # ORDER BY ... NULLS FIRST/LAST


@dataclass
class ColumnRef:
    """Reference to a column, possibly qualified with table."""
    column: str
    table: Optional[str] = None
    alias: Optional[str] = None
    
    def qualified(self) -> str:
        if self.table:
            return f"{self.table}.{self.column}"
        return self.column
    
    def render(self) -> str:
        result = self.qualified()
        if self.alias:
            result += f" AS {self.alias}"
        return result


@dataclass
class AggExpr:
    """Aggregation expression."""
    func: str  # COUNT, SUM, AVG, MIN, MAX, COUNT_DISTINCT
    column: ColumnRef
    alias: Optional[str] = None
    distinct: bool = False
    
    def render(self) -> str:
        col = self.column.qualified()
        if self.func == "COUNT_DISTINCT" or (self.func == "COUNT" and self.distinct):
            result = f"COUNT(DISTINCT {col})"
        else:
            result = f"{self.func}({col})"
        if self.alias:
            result += f" AS {self.alias}"
        return result


class SQLModule(ABC):
    """Base class for SQL modules."""
    
    @property
    @abstractmethod
    def capabilities(self) -> Set[SQLCapability]:
        """SQL capabilities required by this module."""
        pass
    
    @abstractmethod
    def render(self, dialect: str = "sqlite") -> str:
        """Render this module to SQL."""
        pass
    
    def requires(self, cap: SQLCapability) -> bool:
        """Check if this module requires a capability."""
        return cap in self.capabilities


@dataclass
class CountByGroup(SQLModule):
    """Count rows grouped by one or more columns.
    
    Pattern: SELECT group_cols, COUNT(*) FROM table GROUP BY group_cols
    
    Example:
        CountByGroup(table="orders", group_by=["customer_id", "status"])
        -> SELECT customer_id, status, COUNT(*) AS count FROM orders GROUP BY customer_id, status
    """
    table: str
    group_by: List[str]
    count_alias: str = "count"
    having_min: Optional[int] = None  # HAVING COUNT(*) >= N
    
    @property
    def capabilities(self) -> Set[SQLCapability]:
        return set()
    
    def render(self, dialect: str = "sqlite") -> str:
        cols = ", ".join(self.group_by)
        sql = f"SELECT {cols}, COUNT(*) AS {self.count_alias} FROM {self.table} GROUP BY {cols}"
        if self.having_min is not None:
            sql += f" HAVING COUNT(*) >= {self.having_min}"
        return sql


@dataclass
class TopN(SQLModule):
    """Get top N rows by some ordering.
    
    Pattern: SELECT cols FROM table ORDER BY order_col DESC LIMIT n
    
    Example:
        TopN(table="products", select=["name", "price"], order_by="price", n=10)
        -> SELECT name, price FROM products ORDER BY price DESC LIMIT 10
    """
    table: str
    select: List[str]
    order_by: str
    n: int
    descending: bool = True
    where: Optional[str] = None
    
    @property
    def capabilities(self) -> Set[SQLCapability]:
        return set()
    
    def render(self, dialect: str = "sqlite") -> str:
        cols = ", ".join(self.select) if self.select else "*"
        direction = "DESC" if self.descending else "ASC"
        sql = f"SELECT {cols} FROM {self.table}"
        if self.where:
            sql += f" WHERE {self.where}"
        sql += f" ORDER BY {self.order_by} {direction} LIMIT {self.n}"
        return sql


@dataclass
class TopNPerGroup(SQLModule):
    """Get top N rows within each group (requires window functions).
    
    Pattern: WITH ranked AS (
               SELECT *, ROW_NUMBER() OVER (PARTITION BY group_col ORDER BY order_col DESC) AS rn
               FROM table
             ) SELECT * FROM ranked WHERE rn <= N
    
    Example:
        TopNPerGroup(table="sales", group_by="region", order_by="amount", n=3)
        -> Top 3 sales per region
    """
    table: str
    select: List[str]
    group_by: str
    order_by: str
    n: int
    descending: bool = True
    
    @property
    def capabilities(self) -> Set[SQLCapability]:
        return {SQLCapability.WINDOW_FUNCTIONS, SQLCapability.CTE}
    
    def render(self, dialect: str = "sqlite") -> str:
        cols = ", ".join(self.select) if self.select else "*"
        direction = "DESC" if self.descending else "ASC"
        
        # Use QUALIFY if available (Snowflake, BigQuery)
        if dialect in ("snowflake", "bigquery"):
            return (
                f"SELECT {cols} FROM {self.table} "
                f"QUALIFY ROW_NUMBER() OVER (PARTITION BY {self.group_by} ORDER BY {self.order_by} {direction}) <= {self.n}"
            )
        
        # Standard CTE approach
        return (
            f"WITH ranked AS ("
            f"SELECT *, ROW_NUMBER() OVER (PARTITION BY {self.group_by} ORDER BY {self.order_by} {direction}) AS _rn "
            f"FROM {self.table}"
            f") SELECT {cols} FROM ranked WHERE _rn <= {self.n}"
        )


@dataclass 
class TimeGroupAggregate(SQLModule):
    """Aggregate by time periods.
    
    Pattern: SELECT DATE_TRUNC(granularity, time_col), AGG(value_col) 
             FROM table GROUP BY 1
    
    Example:
        TimeGroupAggregate(table="orders", time_col="order_date", granularity="month",
                          aggregations=[("SUM", "amount")])
        -> Monthly order totals
    """
    table: str
    time_col: str
    granularity: str  # day, week, month, quarter, year
    aggregations: List[tuple]  # [(func, col), ...]
    time_alias: str = "period"
    where: Optional[str] = None
    
    @property
    def capabilities(self) -> Set[SQLCapability]:
        return set()  # DATE_TRUNC is widely supported
    
    def _date_trunc(self, dialect: str) -> str:
        """Render DATE_TRUNC for the dialect."""
        if dialect == "sqlite":
            # SQLite uses strftime
            fmt_map = {
                "day": "%Y-%m-%d",
                "week": "%Y-%W",
                "month": "%Y-%m",
                "quarter": "%Y-Q",  # Approximate
                "year": "%Y",
            }
            fmt = fmt_map.get(self.granularity.lower(), "%Y-%m-%d")
            return f"strftime('{fmt}', {self.time_col})"
        elif dialect == "bigquery":
            return f"DATE_TRUNC({self.time_col}, {self.granularity.upper()})"
        else:
            # PostgreSQL, Snowflake style
            return f"DATE_TRUNC('{self.granularity}', {self.time_col})"
    
    def render(self, dialect: str = "sqlite") -> str:
        date_expr = self._date_trunc(dialect)
        agg_exprs = [f"{func}({col}) AS {col}_{func.lower()}" 
                     for func, col in self.aggregations]
        
        sql = f"SELECT {date_expr} AS {self.time_alias}, {', '.join(agg_exprs)} FROM {self.table}"
        if self.where:
            sql += f" WHERE {self.where}"
        sql += " GROUP BY 1 ORDER BY 1"
        return sql


@dataclass
class ExistsFilter(SQLModule):
    """Filter rows based on existence in a subquery.
    
    Pattern: SELECT * FROM table WHERE EXISTS (SELECT 1 FROM other WHERE ...)
    
    Example:
        ExistsFilter(table="customers", exists_table="orders", 
                    join_condition="customers.id = orders.customer_id")
        -> Customers who have placed orders
    """
    table: str
    select: List[str]
    exists_table: str
    join_condition: str
    negate: bool = False  # NOT EXISTS
    
    @property
    def capabilities(self) -> Set[SQLCapability]:
        return set()
    
    def render(self, dialect: str = "sqlite") -> str:
        cols = ", ".join(self.select) if self.select else "*"
        exists_kw = "NOT EXISTS" if self.negate else "EXISTS"
        return (
            f"SELECT {cols} FROM {self.table} "
            f"WHERE {exists_kw} (SELECT 1 FROM {self.exists_table} WHERE {self.join_condition})"
        )


@dataclass
class RankWindow(SQLModule):
    """Add ranking column to results.
    
    Pattern: SELECT *, RANK() OVER (ORDER BY col DESC) AS rank FROM table
    
    Example:
        RankWindow(table="products", order_by="sales", rank_alias="sales_rank")
    """
    table: str
    select: List[str]
    order_by: str
    rank_func: str = "ROW_NUMBER"  # ROW_NUMBER, RANK, DENSE_RANK
    rank_alias: str = "rank"
    partition_by: Optional[str] = None
    descending: bool = True
    where: Optional[str] = None
    
    @property
    def capabilities(self) -> Set[SQLCapability]:
        return {SQLCapability.WINDOW_FUNCTIONS}
    
    def render(self, dialect: str = "sqlite") -> str:
        cols = ", ".join(self.select) if self.select else "*"
        direction = "DESC" if self.descending else "ASC"
        
        partition = f"PARTITION BY {self.partition_by} " if self.partition_by else ""
        window = f"{self.rank_func}() OVER ({partition}ORDER BY {self.order_by} {direction})"
        
        sql = f"SELECT {cols}, {window} AS {self.rank_alias} FROM {self.table}"
        if self.where:
            sql += f" WHERE {self.where}"
        return sql


@dataclass
class PivotAggregate(SQLModule):
    """Pivot rows to columns using conditional aggregation.
    
    Pattern: SELECT group_col,
                    SUM(CASE WHEN pivot_col = 'A' THEN value_col END) AS A,
                    SUM(CASE WHEN pivot_col = 'B' THEN value_col END) AS B
             FROM table GROUP BY group_col
    
    Example:
        PivotAggregate(table="sales", group_by="region", pivot_col="product",
                      pivot_values=["A", "B", "C"], value_col="amount", agg_func="SUM")
    """
    table: str
    group_by: str
    pivot_col: str
    pivot_values: List[str]
    value_col: str
    agg_func: str = "SUM"
    
    @property
    def capabilities(self) -> Set[SQLCapability]:
        return set()  # CASE WHEN is universal
    
    def render(self, dialect: str = "sqlite") -> str:
        pivot_exprs = []
        for val in self.pivot_values:
            safe_alias = val.replace(" ", "_").replace("-", "_")
            pivot_exprs.append(
                f"{self.agg_func}(CASE WHEN {self.pivot_col} = '{val}' THEN {self.value_col} END) AS {safe_alias}"
            )
        
        return (
            f"SELECT {self.group_by}, {', '.join(pivot_exprs)} "
            f"FROM {self.table} GROUP BY {self.group_by}"
        )


@dataclass
class JoinAggregate(SQLModule):
    """Join tables and aggregate.
    
    Pattern: SELECT t1.col, AGG(t2.col) FROM t1 JOIN t2 ON ... GROUP BY t1.col
    
    Example:
        JoinAggregate(
            main_table="customers", join_table="orders",
            join_on="customers.id = orders.customer_id",
            select=["customers.name"], 
            aggregations=[("COUNT", "orders.id"), ("SUM", "orders.amount")]
        )
    """
    main_table: str
    join_table: str
    join_on: str
    select: List[str]
    aggregations: List[tuple]  # [(func, col), ...]
    join_type: str = "LEFT"
    group_by: Optional[List[str]] = None
    having: Optional[str] = None
    
    @property
    def capabilities(self) -> Set[SQLCapability]:
        if self.join_type.upper() == "FULL OUTER":
            return {SQLCapability.FULL_OUTER_JOIN}
        return set()
    
    def render(self, dialect: str = "sqlite") -> str:
        select_cols = ", ".join(self.select)
        agg_exprs = [f"{func}({col}) AS {col.split('.')[-1]}_{func.lower()}" 
                     for func, col in self.aggregations]
        
        group_cols = self.group_by if self.group_by else self.select
        
        sql = (
            f"SELECT {select_cols}, {', '.join(agg_exprs)} "
            f"FROM {self.main_table} "
            f"{self.join_type} JOIN {self.join_table} ON {self.join_on} "
            f"GROUP BY {', '.join(group_cols)}"
        )
        if self.having:
            sql += f" HAVING {self.having}"
        return sql


@dataclass
class CompareToTotal(SQLModule):
    """Compare values to totals (requires window functions or subquery).
    
    Pattern: SELECT col, value, value / SUM(value) OVER () AS pct_of_total
    
    Example:
        CompareToTotal(table="sales", group_by="region", value_col="amount")
        -> Each region's sales as percentage of total
    """
    table: str
    group_by: str
    value_col: str
    agg_func: str = "SUM"
    pct_alias: str = "pct_of_total"
    
    @property
    def capabilities(self) -> Set[SQLCapability]:
        return {SQLCapability.WINDOW_FUNCTIONS}
    
    def render(self, dialect: str = "sqlite") -> str:
        return (
            f"SELECT {self.group_by}, "
            f"{self.agg_func}({self.value_col}) AS total, "
            f"ROUND(100.0 * {self.agg_func}({self.value_col}) / "
            f"SUM({self.agg_func}({self.value_col})) OVER (), 2) AS {self.pct_alias} "
            f"FROM {self.table} GROUP BY {self.group_by}"
        )


# Module registry for easy lookup
MODULE_REGISTRY: Dict[str, type] = {
    "count_by_group": CountByGroup,
    "top_n": TopN,
    "top_n_per_group": TopNPerGroup,
    "time_group_aggregate": TimeGroupAggregate,
    "exists_filter": ExistsFilter,
    "rank_window": RankWindow,
    "pivot_aggregate": PivotAggregate,
    "join_aggregate": JoinAggregate,
    "compare_to_total": CompareToTotal,
}


def get_module(name: str) -> type:
    """Get a module class by name."""
    if name not in MODULE_REGISTRY:
        raise ValueError(f"Unknown module: {name}. Available: {list(MODULE_REGISTRY.keys())}")
    return MODULE_REGISTRY[name]


def check_capabilities(modules: List[SQLModule], available: Set[SQLCapability]) -> List[str]:
    """Check if all modules can be executed with available capabilities.
    
    Returns list of error messages for unsatisfied capabilities.
    """
    errors = []
    for module in modules:
        missing = module.capabilities - available
        if missing:
            errors.append(
                f"{module.__class__.__name__} requires: {', '.join(c.name for c in missing)}"
            )
    return errors


# Dialect capability profiles
DIALECT_CAPABILITIES: Dict[str, Set[SQLCapability]] = {
    "sqlite": {
        SQLCapability.CTE,
        SQLCapability.WINDOW_FUNCTIONS,
        SQLCapability.EXCEPT_INTERSECT,
    },
    "postgresql": {
        SQLCapability.CTE,
        SQLCapability.WINDOW_FUNCTIONS,
        SQLCapability.LATERAL_JOIN,
        SQLCapability.ARRAY_AGG,
        SQLCapability.JSON_FUNCTIONS,
        SQLCapability.EXCEPT_INTERSECT,
        SQLCapability.FULL_OUTER_JOIN,
        SQLCapability.NULLS_FIRST_LAST,
    },
    "mysql": {
        SQLCapability.CTE,
        SQLCapability.WINDOW_FUNCTIONS,
        SQLCapability.JSON_FUNCTIONS,
    },
    "bigquery": {
        SQLCapability.CTE,
        SQLCapability.WINDOW_FUNCTIONS,
        SQLCapability.QUALIFY,
        SQLCapability.ARRAY_AGG,
        SQLCapability.JSON_FUNCTIONS,
        SQLCapability.EXCEPT_INTERSECT,
        SQLCapability.FULL_OUTER_JOIN,
        SQLCapability.NULLS_FIRST_LAST,
    },
    "snowflake": {
        SQLCapability.CTE,
        SQLCapability.WINDOW_FUNCTIONS,
        SQLCapability.QUALIFY,
        SQLCapability.LATERAL_JOIN,
        SQLCapability.ARRAY_AGG,
        SQLCapability.JSON_FUNCTIONS,
        SQLCapability.PIVOT,
        SQLCapability.EXCEPT_INTERSECT,
        SQLCapability.FULL_OUTER_JOIN,
        SQLCapability.NULLS_FIRST_LAST,
    },
}


def get_dialect_capabilities(dialect: str) -> Set[SQLCapability]:
    """Get capabilities for a dialect."""
    return DIALECT_CAPABILITIES.get(dialect.lower(), set())
