"""Tests for module promoter."""


from nl2sql.contracts import Spec, SelectExpr, FilterSpec, JoinSpec, OrderSpec
from nl2sql.module_promoter import (
    PatternType,
    PatternMatch,
    PromotionResult,
    ModulePromoter,
    promote_spec,
    suggest_module,
    PatternStats,
)
from nl2sql.modules import CountByGroup, TopN, TimeGroupAggregate, JoinAggregate


class TestPatternMatch:
    def test_basic_match(self):
        match = PatternMatch(
            pattern=PatternType.COUNT_BY_GROUP,
            confidence=0.9,
            module_class=CountByGroup,
            explanation="test",
        )
        assert match.confidence == 0.9
        assert match.module_class == CountByGroup
    
    def test_can_use_module_sqlite(self):
        match = PatternMatch(
            pattern=PatternType.COUNT_BY_GROUP,
            confidence=0.9,
            module_class=CountByGroup,
            module_kwargs={"table": "t", "group_by": ["c"]},
        )
        assert match.can_use_module("sqlite")
    
    def test_can_use_module_no_class(self):
        match = PatternMatch(
            pattern=PatternType.UNKNOWN,
            confidence=0.5,
            module_class=None,
        )
        assert not match.can_use_module("sqlite")


class TestPromotionResult:
    def test_has_match_false_when_empty(self):
        result = PromotionResult()
        assert not result.has_match
    
    def test_has_match_false_when_low_confidence(self):
        result = PromotionResult(
            best_match=PatternMatch(
                pattern=PatternType.UNKNOWN,
                confidence=0.3,
            )
        )
        assert not result.has_match
    
    def test_has_match_true_when_high_confidence(self):
        result = PromotionResult(
            best_match=PatternMatch(
                pattern=PatternType.COUNT_BY_GROUP,
                confidence=0.9,
                module_class=CountByGroup,
            )
        )
        assert result.has_match


class TestModulePromoter:
    def test_detect_count_by_group(self):
        spec = Spec(
            select=[
                SelectExpr(column="country"),
                SelectExpr(column="*", aggregation="COUNT", alias="count"),
            ],
            from_tables=["singer"],
            group_by=["country"],
        )
        
        promoter = ModulePromoter()
        result = promoter.analyze(spec)
        
        assert result.has_match
        assert result.best_match.pattern == PatternType.COUNT_BY_GROUP
        assert result.best_match.module_class == CountByGroup
    
    def test_detect_top_n(self):
        spec = Spec(
            select=[
                SelectExpr(column="name"),
                SelectExpr(column="price"),
            ],
            from_tables=["products"],
            order_by=[OrderSpec(column="price", direction="DESC")],
            limit=10,
        )
        
        promoter = ModulePromoter()
        result = promoter.analyze(spec)
        
        assert result.has_match
        assert result.best_match.pattern == PatternType.TOP_N
        assert result.best_match.module_class == TopN
        assert result.best_match.module_kwargs["n"] == 10
    
    def test_detect_time_aggregate(self):
        spec = Spec(
            select=[
                SelectExpr(column="order_month"),
                SelectExpr(column="amount", aggregation="SUM", alias="total"),
            ],
            from_tables=["orders"],
            group_by=["order_month"],
        )
        
        promoter = ModulePromoter()
        result = promoter.analyze(spec)
        
        assert result.has_match
        assert result.best_match.pattern == PatternType.TIME_AGGREGATE
        assert result.best_match.module_class == TimeGroupAggregate
    
    def test_detect_join_aggregate(self):
        spec = Spec(
            select=[
                SelectExpr(column="customers.name"),
                SelectExpr(column="orders.id", aggregation="COUNT", alias="order_count"),
            ],
            from_tables=["customers"],
            joins=[
                JoinSpec(
                    table="orders",
                    join_type="LEFT",
                    on_left="customers.id",
                    on_right="orders.customer_id",
                )
            ],
            group_by=["customers.name"],
        )
        
        promoter = ModulePromoter()
        result = promoter.analyze(spec)
        
        assert result.has_match
        # JoinAggregate should be in matches (may not be best due to CountByGroup higher confidence)
        join_matches = [m for m in result.matches if m.pattern == PatternType.JOIN_AGGREGATE]
        assert len(join_matches) > 0
        assert join_matches[0].module_class == JoinAggregate
    
    def test_simple_select_no_match(self):
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["users"],
        )
        
        promoter = ModulePromoter()
        result = promoter.analyze(spec)
        
        # Simple SELECT * should not match any pattern
        assert not result.has_match or result.best_match.confidence < 0.5
    
    def test_complexity_simple(self):
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["users"],
        )
        
        promoter = ModulePromoter()
        result = promoter.analyze(spec)
        
        assert result.spec_complexity == "simple"
    
    def test_complexity_moderate(self):
        spec = Spec(
            select=[
                SelectExpr(column="name"),
                SelectExpr(column="age"),
                SelectExpr(column="id", aggregation="COUNT"),
            ],
            from_tables=["users"],
            group_by=["name", "age"],
            order_by=[OrderSpec(column="name")],
        )
        
        promoter = ModulePromoter()
        result = promoter.analyze(spec)
        
        assert result.spec_complexity in ("moderate", "simple")
    
    def test_complexity_complex(self):
        spec = Spec(
            select=[
                SelectExpr(column="a"),
                SelectExpr(column="b"),
                SelectExpr(column="c"),
                SelectExpr(column="d", aggregation="SUM"),
                SelectExpr(column="e", aggregation="COUNT"),
            ],
            from_tables=["t1"],
            joins=[
                JoinSpec(table="t2", on_left="t1.id", on_right="t2.t1_id"),
                JoinSpec(table="t3", on_left="t2.id", on_right="t3.t2_id"),
            ],
            group_by=["a", "b", "c"],
            having=[FilterSpec(column="SUM(d)", op=">", value="100")],
        )
        
        promoter = ModulePromoter()
        result = promoter.analyze(spec)
        
        assert result.spec_complexity == "complex"


class TestConvenienceFunctions:
    def test_promote_spec(self):
        spec = Spec(
            select=[
                SelectExpr(column="status"),
                SelectExpr(column="*", aggregation="COUNT"),
            ],
            from_tables=["orders"],
            group_by=["status"],
        )
        
        result = promote_spec(spec, dialect="sqlite")
        assert result.has_match
    
    def test_suggest_module(self):
        spec = Spec(
            select=[
                SelectExpr(column="name"),
                SelectExpr(column="sales"),
            ],
            from_tables=["products"],
            order_by=[OrderSpec(column="sales", direction="DESC")],
            limit=5,
        )
        
        suggestion = suggest_module(spec)
        assert suggestion is not None
        assert "TopN" in suggestion
    
    def test_suggest_module_no_match(self):
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["t"],
        )
        
        suggestion = suggest_module(spec)
        assert suggestion is None


class TestPatternStats:
    def test_record_success(self):
        stats = PatternStats()
        stats.record_success(PatternType.COUNT_BY_GROUP, "CountByGroup")
        stats.record_success(PatternType.COUNT_BY_GROUP, "CountByGroup")
        
        assert stats.pattern_counts[PatternType.COUNT_BY_GROUP] == 2
        assert stats.successful_modules["CountByGroup"] == 2
    
    def test_record_failure(self):
        stats = PatternStats()
        stats.record_failure(PatternType.TOP_N, "TopN")
        
        assert stats.failed_modules["TopN"] == 1
    
    def test_success_rate(self):
        stats = PatternStats()
        stats.record_success(PatternType.COUNT_BY_GROUP, "CountByGroup")
        stats.record_success(PatternType.COUNT_BY_GROUP, "CountByGroup")
        stats.record_success(PatternType.COUNT_BY_GROUP, "CountByGroup")
        stats.record_failure(PatternType.COUNT_BY_GROUP, "CountByGroup")
        
        rate = stats.get_success_rate("CountByGroup")
        assert rate == 0.75
    
    def test_success_rate_no_data(self):
        stats = PatternStats()
        rate = stats.get_success_rate("Unknown")
        assert rate == 0.0


class TestDialectCompatibility:
    def test_window_function_sqlite(self):
        # SQLite supports window functions
        spec = Spec(
            select=[
                SelectExpr(column="name"),
                SelectExpr(column="ROW_NUMBER() OVER (ORDER BY sales)", aggregation="ROW_NUMBER"),
            ],
            from_tables=["products"],
        )
        
        promoter = ModulePromoter(dialect="sqlite")
        result = promoter.analyze(spec)
        
        # If matched, should be compatible with SQLite
        if result.has_match:
            assert result.best_match.can_use_module("sqlite")
