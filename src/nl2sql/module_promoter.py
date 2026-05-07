"""Module promoter - detects query patterns and suggests appropriate modules.

This module analyzes Spec objects to identify common SQL patterns and
recommends predefined modules that can be used instead of raw SQL generation.

Pattern detection is based on:
- SELECT clause structure (aggregations, columns)
- GROUP BY presence and columns
- ORDER BY with LIMIT (TopN patterns)
- Window function usage
- Subquery patterns
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Type, cast

from .contracts import Spec
from .modules import (
    SQLModule,
    CountByGroup,
    TopN,
    TopNPerGroup,
    TimeGroupAggregate,
    RankWindow,
    PivotAggregate,
    JoinAggregate,
    CompareToTotal,
    get_dialect_capabilities,
)

logger = logging.getLogger("nl2sql")


class PatternType(Enum):
    """Types of query patterns we can detect."""
    COUNT_BY_GROUP = auto()        # SELECT col, COUNT(*) GROUP BY col
    TOP_N = auto()                 # SELECT ... ORDER BY ... LIMIT N
    TOP_N_PER_GROUP = auto()       # TopN within each group (window function)
    TIME_AGGREGATE = auto()        # GROUP BY time column
    EXISTS_FILTER = auto()         # WHERE EXISTS (subquery)
    RANK_WINDOW = auto()           # SELECT with ROW_NUMBER/RANK
    PIVOT = auto()                 # Conditional aggregation pivot
    JOIN_AGGREGATE = auto()        # JOIN with GROUP BY
    COMPARE_TO_TOTAL = auto()      # Percentage of total
    SIMPLE_SELECT = auto()         # Basic SELECT without patterns
    UNKNOWN = auto()               # No recognized pattern


@dataclass
class PatternMatch:
    """Result of pattern matching."""
    pattern: PatternType
    confidence: float              # 0.0 to 1.0
    module_class: Optional[Type[SQLModule]] = None
    module_kwargs: Dict = field(default_factory=dict)
    explanation: str = ""
    
    def can_use_module(self, dialect: str) -> bool:
        """Check if the matched module can be used with the dialect."""
        if self.module_class is None:
            return False
        
        # Create a dummy instance to check capabilities
        try:
            # Most modules need at least a table
            module_cls = cast(Type[Any], self.module_class)
            dummy = module_cls(table="t", **self._minimal_kwargs())
            required = dummy.capabilities
            available = get_dialect_capabilities(dialect)
            return required.issubset(available)
        except Exception:
            return True  # Assume compatible if we can't check
    
    def _minimal_kwargs(self) -> Dict:
        """Get minimal kwargs for capability checking."""
        cls = self.module_class
        if cls == CountByGroup:
            return {"group_by": ["c"]}
        elif cls == TopN:
            return {"select": ["c"], "order_by": "c", "n": 1}
        elif cls == TopNPerGroup:
            return {"select": ["c"], "group_by": "c", "order_by": "c", "n": 1}
        elif cls == TimeGroupAggregate:
            return {"time_col": "t", "granularity": "day", "aggregations": []}
        elif cls == RankWindow:
            return {"select": ["c"], "order_by": "c"}
        elif cls == PivotAggregate:
            return {"group_by": "g", "pivot_col": "p", "pivot_values": [], "value_col": "v"}
        elif cls == JoinAggregate:
            return {"join_table": "t2", "join_on": "t.id = t2.id", "select": ["c"], "aggregations": []}
        elif cls == CompareToTotal:
            return {"group_by": "g", "value_col": "v"}
        return {}


@dataclass
class PromotionResult:
    """Result of module promotion analysis."""
    matches: List[PatternMatch] = field(default_factory=list)
    best_match: Optional[PatternMatch] = None
    spec_complexity: str = "simple"  # simple, moderate, complex
    
    @property
    def has_match(self) -> bool:
        return self.best_match is not None and self.best_match.confidence > 0.5


class ModulePromoter:
    """Analyzes Specs and suggests appropriate modules."""
    
    def __init__(self, dialect: str = "sqlite"):
        self.dialect = dialect
        self.available_capabilities = get_dialect_capabilities(dialect)
    
    def analyze(self, spec: Spec) -> PromotionResult:
        """Analyze a Spec and find matching patterns."""
        result = PromotionResult()
        
        # Determine complexity
        result.spec_complexity = self._assess_complexity(spec)
        
        # Try each pattern detector
        detectors = [
            self._detect_count_by_group,
            self._detect_top_n,
            self._detect_time_aggregate,
            self._detect_join_aggregate,
            self._detect_compare_to_total,
            self._detect_rank_window,
        ]
        
        for detector in detectors:
            match = detector(spec)
            if match and match.confidence > 0.3:
                result.matches.append(match)
        
        # Sort by confidence and pick best
        if result.matches:
            result.matches.sort(key=lambda m: m.confidence, reverse=True)
            # Filter by dialect compatibility
            compatible = [m for m in result.matches if m.can_use_module(self.dialect)]
            if compatible:
                result.best_match = compatible[0]
            elif result.matches:
                result.best_match = result.matches[0]
        
        return result
    
    def _assess_complexity(self, spec: Spec) -> str:
        """Assess the complexity of a spec."""
        score = 0
        
        # More select expressions = more complex
        score += len(spec.select)
        
        # Aggregations add complexity
        score += sum(1 for s in spec.select if s.aggregation)
        
        # Joins add complexity
        score += len(spec.joins) * 2
        
        # Subqueries/CTEs are complex
        score += len(spec.ctes) * 3
        
        # GROUP BY adds complexity
        score += len(spec.group_by)
        
        # HAVING is complex
        score += len(spec.having) * 2
        
        if score <= 3:
            return "simple"
        elif score <= 8:
            return "moderate"
        else:
            return "complex"
    
    def _detect_count_by_group(self, spec: Spec) -> Optional[PatternMatch]:
        """Detect COUNT(*) GROUP BY pattern."""
        if not spec.group_by:
            return None
        
        # Look for COUNT aggregation
        count_cols = [s for s in spec.select if s.aggregation and "COUNT" in s.aggregation.upper()]
        if not count_cols:
            return None
        
        # Check if all non-aggregated columns are in GROUP BY
        non_agg = [s.column for s in spec.select if not s.aggregation]
        group_by_lower = [g.lower() for g in spec.group_by]
        
        if all(c.lower() in group_by_lower or c.split(".")[-1].lower() in group_by_lower 
               for c in non_agg):
            confidence = 0.9 if len(count_cols) == 1 else 0.7
            
            table = spec.from_tables[0] if spec.from_tables else ""
            
            return PatternMatch(
                pattern=PatternType.COUNT_BY_GROUP,
                confidence=confidence,
                module_class=CountByGroup,
                module_kwargs={
                    "table": table,
                    "group_by": spec.group_by,
                    "count_alias": count_cols[0].alias or "count",
                },
                explanation=f"COUNT grouped by {', '.join(spec.group_by)}",
            )
        
        return None
    
    def _detect_top_n(self, spec: Spec) -> Optional[PatternMatch]:
        """Detect ORDER BY ... LIMIT N pattern."""
        if spec.limit is None or not spec.order_by:
            return None
        
        # Simple TopN if no GROUP BY or aggregation
        has_aggregation = any(s.aggregation for s in spec.select)
        
        if not spec.group_by and not has_aggregation:
            order = spec.order_by[0]
            table = spec.from_tables[0] if spec.from_tables else ""
            select_cols = [s.column for s in spec.select] if spec.select else ["*"]
            
            return PatternMatch(
                pattern=PatternType.TOP_N,
                confidence=0.9,
                module_class=TopN,
                module_kwargs={
                    "table": table,
                    "select": select_cols,
                    "order_by": order.column,
                    "n": spec.limit,
                    "descending": order.direction.upper() == "DESC",
                },
                explanation=f"Top {spec.limit} by {order.column}",
            )
        
        return None
    
    def _detect_time_aggregate(self, spec: Spec) -> Optional[PatternMatch]:
        """Detect time-based aggregation pattern."""
        if not spec.group_by:
            return None
        
        # Look for time-related columns in GROUP BY
        time_patterns = ["date", "day", "week", "month", "quarter", "year", "time"]
        time_cols = []
        
        for col in spec.group_by:
            col_lower = col.lower()
            if any(p in col_lower for p in time_patterns):
                time_cols.append(col)
        
        if not time_cols:
            return None
        
        # Look for aggregations
        aggregations = [(s.aggregation, s.column) for s in spec.select if s.aggregation]
        
        if aggregations:
            time_col = time_cols[0]
            granularity = self._infer_granularity(time_col)
            table = spec.from_tables[0] if spec.from_tables else ""
            
            return PatternMatch(
                pattern=PatternType.TIME_AGGREGATE,
                confidence=0.8,
                module_class=TimeGroupAggregate,
                module_kwargs={
                    "table": table,
                    "time_col": time_col,
                    "granularity": granularity,
                    "aggregations": aggregations,
                },
                explanation=f"Aggregate by {granularity} ({time_col})",
            )
        
        return None
    
    def _infer_granularity(self, col: str) -> str:
        """Infer time granularity from column name."""
        col_lower = col.lower()
        if "year" in col_lower:
            return "year"
        elif "quarter" in col_lower:
            return "quarter"
        elif "month" in col_lower:
            return "month"
        elif "week" in col_lower:
            return "week"
        elif "day" in col_lower or "date" in col_lower:
            return "day"
        return "day"
    
    def _detect_join_aggregate(self, spec: Spec) -> Optional[PatternMatch]:
        """Detect JOIN with aggregation pattern."""
        if not spec.joins or not spec.group_by:
            return None
        
        aggregations = [(s.aggregation, s.column) for s in spec.select if s.aggregation]
        if not aggregations:
            return None
        
        non_agg_cols = [s.column for s in spec.select if not s.aggregation]
        join = spec.joins[0]
        main_table = spec.from_tables[0] if spec.from_tables else ""
        
        return PatternMatch(
            pattern=PatternType.JOIN_AGGREGATE,
            confidence=0.75,
            module_class=JoinAggregate,
            module_kwargs={
                "main_table": main_table,
                "join_table": join.table,
                "join_on": f"{join.on_left} = {join.on_right}",
                "select": non_agg_cols,
                "aggregations": aggregations,
                "join_type": join.join_type,
            },
            explanation=f"Join {main_table} with {join.table} and aggregate",
        )
    
    def _detect_compare_to_total(self, spec: Spec) -> Optional[PatternMatch]:
        """Detect percentage of total pattern."""
        if not spec.group_by:
            return None
        
        # Look for division or percentage calculation hints
        # This is heuristic - look for SUM with division
        sum_cols = [s for s in spec.select if s.aggregation and s.aggregation.upper() == "SUM"]
        
        if len(sum_cols) >= 1 and len(spec.group_by) == 1:
            table = spec.from_tables[0] if spec.from_tables else ""
            
            return PatternMatch(
                pattern=PatternType.COMPARE_TO_TOTAL,
                confidence=0.5,  # Lower confidence - needs more signals
                module_class=CompareToTotal,
                module_kwargs={
                    "table": table,
                    "group_by": spec.group_by[0],
                    "value_col": sum_cols[0].column,
                },
                explanation=f"Compare {sum_cols[0].column} to total by {spec.group_by[0]}",
            )
        
        return None
    
    def _detect_rank_window(self, spec: Spec) -> Optional[PatternMatch]:
        """Detect window function ranking pattern."""
        # Look for ROW_NUMBER, RANK, DENSE_RANK in select
        rank_funcs = ["ROW_NUMBER", "RANK", "DENSE_RANK", "NTILE"]
        
        for sel in spec.select:
            if sel.aggregation:
                for func in rank_funcs:
                    if func in sel.aggregation.upper():
                        table = spec.from_tables[0] if spec.from_tables else ""
                        select_cols = [s.column for s in spec.select if s != sel]
                        
                        return PatternMatch(
                            pattern=PatternType.RANK_WINDOW,
                            confidence=0.85,
                            module_class=RankWindow,
                            module_kwargs={
                                "table": table,
                                "select": select_cols or ["*"],
                                "order_by": spec.order_by[0].column if spec.order_by else sel.column,
                                "rank_func": func,
                            },
                            explanation=f"Ranking with {func}",
                        )
        
        return None


def promote_spec(spec: Spec, dialect: str = "sqlite") -> PromotionResult:
    """Convenience function to analyze a spec for module promotion."""
    promoter = ModulePromoter(dialect)
    return promoter.analyze(spec)


def suggest_module(spec: Spec, dialect: str = "sqlite") -> Optional[str]:
    """Get a simple suggestion string for the best matching module."""
    result = promote_spec(spec, dialect)
    
    if result.has_match:
        match = result.best_match
        if match is None or match.module_class is None:
            return None
        return f"Consider using {match.module_class.__name__}: {match.explanation}"
    
    return None


# Pattern statistics for learning (future use)
@dataclass
class PatternStats:
    """Statistics about pattern usage for learning."""
    pattern_counts: Dict[PatternType, int] = field(default_factory=dict)
    successful_modules: Dict[str, int] = field(default_factory=dict)
    failed_modules: Dict[str, int] = field(default_factory=dict)
    
    def record_success(self, pattern: PatternType, module_name: str) -> None:
        self.pattern_counts[pattern] = self.pattern_counts.get(pattern, 0) + 1
        self.successful_modules[module_name] = self.successful_modules.get(module_name, 0) + 1
    
    def record_failure(self, pattern: PatternType, module_name: str) -> None:
        self.failed_modules[module_name] = self.failed_modules.get(module_name, 0) + 1
    
    def get_success_rate(self, module_name: str) -> float:
        success = self.successful_modules.get(module_name, 0)
        failure = self.failed_modules.get(module_name, 0)
        total = success + failure
        return success / total if total > 0 else 0.0
