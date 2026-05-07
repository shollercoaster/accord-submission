"""Time semantics for query modules.

Time is a first-class citizen in analytics queries. This module tracks:
- Time type: event time vs snapshot time vs timeless
- Granularity: timestamp, date, week, month, quarter, year
- Alignment: whether time values are aligned to boundaries

Common time bugs this catches:
- Joining daily aggregates to raw events without windowing
- Comparing metrics across misaligned time ranges
- Using NOW()/CURRENT_DATE without explicit time zone handling
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Dict


class TimeType(Enum):
    """The type of time semantics for a relation."""
    TIMELESS = auto()      # No time dimension (e.g., dimension tables)
    EVENT_TIME = auto()    # Each row is an event with a timestamp
    SNAPSHOT_TIME = auto() # Each row is a snapshot at a point in time
    WINDOW_TIME = auto()   # Aggregated over a time window


class TimeGranularity(Enum):
    """The granularity of time values."""
    TIMESTAMP = auto()     # Full timestamp with time component
    DATE = auto()          # Day-level granularity
    WEEK = auto()          # Week-level granularity  
    MONTH = auto()         # Month-level granularity
    QUARTER = auto()       # Quarter-level granularity
    YEAR = auto()          # Year-level granularity
    
    def is_coarser_than(self, other: "TimeGranularity") -> bool:
        """Check if this granularity is coarser (less precise) than other."""
        order = [
            TimeGranularity.TIMESTAMP,
            TimeGranularity.DATE,
            TimeGranularity.WEEK,
            TimeGranularity.MONTH,
            TimeGranularity.QUARTER,
            TimeGranularity.YEAR,
        ]
        return order.index(self) > order.index(other)


@dataclass(frozen=True)
class TimeSemantics:
    """Time semantics for a query or module."""
    time_type: TimeType = TimeType.TIMELESS
    time_column: Optional[str] = None           # The column containing time
    granularity: Optional[TimeGranularity] = None
    is_aligned: bool = True                     # True if times are aligned to boundaries
    time_zone: Optional[str] = None             # Explicit time zone if known
    
    @classmethod
    def timeless(cls) -> "TimeSemantics":
        """No time dimension."""
        return cls(time_type=TimeType.TIMELESS)
    
    @classmethod
    def event(
        cls,
        column: str,
        granularity: TimeGranularity = TimeGranularity.TIMESTAMP,
        time_zone: Optional[str] = None,
    ) -> "TimeSemantics":
        """Event time - each row is an event."""
        return cls(
            time_type=TimeType.EVENT_TIME,
            time_column=column,
            granularity=granularity,
            is_aligned=False,
            time_zone=time_zone,
        )
    
    @classmethod
    def snapshot(
        cls,
        column: str,
        granularity: TimeGranularity = TimeGranularity.DATE,
        time_zone: Optional[str] = None,
    ) -> "TimeSemantics":
        """Snapshot time - each row is a state at a point in time."""
        return cls(
            time_type=TimeType.SNAPSHOT_TIME,
            time_column=column,
            granularity=granularity,
            is_aligned=True,
            time_zone=time_zone,
        )
    
    @classmethod
    def window(
        cls,
        column: str,
        granularity: TimeGranularity,
        time_zone: Optional[str] = None,
    ) -> "TimeSemantics":
        """Window time - aggregated over a time period."""
        return cls(
            time_type=TimeType.WINDOW_TIME,
            time_column=column,
            granularity=granularity,
            is_aligned=True,
            time_zone=time_zone,
        )
    
    def __str__(self) -> str:
        if self.time_type == TimeType.TIMELESS:
            return "time=timeless"
        parts = [f"time={self.time_type.name.lower()}"]
        if self.time_column:
            parts.append(f"col={self.time_column}")
        if self.granularity:
            parts.append(f"gran={self.granularity.name.lower()}")
        if self.time_zone:
            parts.append(f"tz={self.time_zone}")
        return ", ".join(parts)


@dataclass
class TimeError:
    """A time semantics validation error."""
    message: str
    severity: str = "error"  # "error" or "warning"
    
    def __str__(self) -> str:
        return f"[{self.severity.upper()}] {self.message}"


@dataclass
class TimeValidationResult:
    """Result of time semantics validation."""
    valid: bool
    errors: List[TimeError] = field(default_factory=list)
    inferred_time: Optional[TimeSemantics] = None


# Time-related column patterns
TIME_COLUMN_PATTERNS: Dict[str, TimeGranularity] = {
    # Timestamp columns
    "timestamp": TimeGranularity.TIMESTAMP,
    "created_at": TimeGranularity.TIMESTAMP,
    "updated_at": TimeGranularity.TIMESTAMP,
    "event_time": TimeGranularity.TIMESTAMP,
    "ts": TimeGranularity.TIMESTAMP,
    
    # Date columns
    "date": TimeGranularity.DATE,
    "day": TimeGranularity.DATE,
    "event_date": TimeGranularity.DATE,
    "order_date": TimeGranularity.DATE,
    
    # Coarser granularities
    "week": TimeGranularity.WEEK,
    "month": TimeGranularity.MONTH,
    "quarter": TimeGranularity.QUARTER,
    "year": TimeGranularity.YEAR,
}


def infer_time_semantics(
    columns: List[str],
    group_by: Optional[List[str]] = None,
    has_aggregation: bool = False,
) -> TimeSemantics:
    """Infer time semantics from query structure.
    
    Args:
        columns: Column names in the query
        group_by: GROUP BY columns if any
        has_aggregation: Whether query has aggregation
    """
    # Find time columns
    time_columns = []
    for col in columns:
        col_lower = col.split(".")[-1].lower()
        if col_lower in TIME_COLUMN_PATTERNS:
            time_columns.append((col, TIME_COLUMN_PATTERNS[col_lower]))
    
    if not time_columns:
        return TimeSemantics.timeless()
    
    # If grouping by time, it's window time
    if group_by:
        for col in group_by:
            col_lower = col.split(".")[-1].lower()
            if col_lower in TIME_COLUMN_PATTERNS:
                return TimeSemantics.window(
                    column=col,
                    granularity=TIME_COLUMN_PATTERNS[col_lower],
                )
    
    # If aggregating without time grouping, result is timeless
    if has_aggregation:
        return TimeSemantics.timeless()
    
    # Default to event time with finest granularity found
    finest = min(time_columns, key=lambda x: list(TimeGranularity).index(x[1]))
    return TimeSemantics.event(
        column=finest[0],
        granularity=finest[1],
    )


def validate_time_join(
    left: TimeSemantics,
    right: TimeSemantics,
) -> TimeValidationResult:
    """Validate that two relations can be joined based on time semantics."""
    errors: List[TimeError] = []
    
    # Timeless can join with anything
    if left.time_type == TimeType.TIMELESS or right.time_type == TimeType.TIMELESS:
        result_time = right if left.time_type == TimeType.TIMELESS else left
        return TimeValidationResult(valid=True, inferred_time=result_time)
    
    # Both have time - check compatibility
    
    # Granularity mismatch warning
    if left.granularity and right.granularity:
        if left.granularity != right.granularity:
            coarser = left if left.granularity.is_coarser_than(right.granularity) else right
            finer = right if coarser == left else left
            coarser_gran = coarser.granularity
            finer_gran = finer.granularity
            assert coarser_gran is not None and finer_gran is not None
            errors.append(TimeError(
                message=f"Joining {finer_gran.name} data with {coarser_gran.name} data - ensure proper alignment",
                severity="warning"
            ))
    
    # Event time joined with window time - potential fan-out
    if (left.time_type == TimeType.EVENT_TIME and right.time_type == TimeType.WINDOW_TIME) or \
       (left.time_type == TimeType.WINDOW_TIME and right.time_type == TimeType.EVENT_TIME):
        errors.append(TimeError(
            message="Joining event-level data with windowed aggregates - verify join keys include time boundaries",
            severity="warning"
        ))
    
    # Different time zones
    if left.time_zone and right.time_zone and left.time_zone != right.time_zone:
        errors.append(TimeError(
            message=f"Joining data with different time zones: {left.time_zone} vs {right.time_zone}",
            severity="error"
        ))
    
    # Infer result time semantics
    # Use finer granularity, prefer event time
    result_gran = left.granularity
    if left.granularity and right.granularity:
        result_gran = left.granularity if not left.granularity.is_coarser_than(right.granularity) else right.granularity
    
    result_type = TimeType.EVENT_TIME
    if left.time_type == TimeType.WINDOW_TIME and right.time_type == TimeType.WINDOW_TIME:
        result_type = TimeType.WINDOW_TIME
    
    result_time = TimeSemantics(
        time_type=result_type,
        time_column=left.time_column or right.time_column,
        granularity=result_gran,
        time_zone=left.time_zone or right.time_zone,
    )
    
    has_errors = any(e.severity == "error" for e in errors)
    return TimeValidationResult(
        valid=not has_errors,
        errors=errors,
        inferred_time=result_time,
    )


def validate_time_filter(
    time_sem: TimeSemantics,
    filter_column: str,
    filter_value: str,
) -> TimeValidationResult:
    """Validate a time-based filter."""
    errors: List[TimeError] = []
    
    # Check for dangerous patterns
    filter_lower = filter_value.lower()
    
    # NOW() or CURRENT_DATE without explicit handling
    if "now()" in filter_lower or "current_date" in filter_lower or "current_timestamp" in filter_lower:
        if not time_sem.time_zone:
            errors.append(TimeError(
                message=f"Using {filter_value} without explicit time zone - results may vary by execution location",
                severity="warning"
            ))
    
    # Relative time expressions
    if "interval" in filter_lower or "ago" in filter_lower:
        errors.append(TimeError(
            message=f"Relative time filter '{filter_value}' - ensure consistent evaluation context",
            severity="warning"
        ))
    
    return TimeValidationResult(
        valid=True,
        errors=errors,
        inferred_time=time_sem,
    )
