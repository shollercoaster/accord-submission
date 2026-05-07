"""Tests for SQL modules."""

import pytest

from nl2sql.modules import (
    SQLCapability,
    CountByGroup,
    TopN,
    TopNPerGroup,
    TimeGroupAggregate,
    ExistsFilter,
    RankWindow,
    PivotAggregate,
    JoinAggregate,
    CompareToTotal,
    get_module,
    check_capabilities,
    get_dialect_capabilities,
)


class TestCountByGroup:
    def test_basic(self):
        m = CountByGroup(table="orders", group_by=["status"])
        sql = m.render()
        assert "SELECT status, COUNT(*) AS count FROM orders GROUP BY status" == sql
    
    def test_multiple_groups(self):
        m = CountByGroup(table="orders", group_by=["customer_id", "status"])
        sql = m.render()
        assert "customer_id, status" in sql
        assert "GROUP BY customer_id, status" in sql
    
    def test_having(self):
        m = CountByGroup(table="orders", group_by=["status"], having_min=5)
        sql = m.render()
        assert "HAVING COUNT(*) >= 5" in sql
    
    def test_no_capabilities(self):
        m = CountByGroup(table="t", group_by=["c"])
        assert m.capabilities == set()


class TestTopN:
    def test_basic(self):
        m = TopN(table="products", select=["name", "price"], order_by="price", n=10)
        sql = m.render()
        assert "SELECT name, price FROM products" in sql
        assert "ORDER BY price DESC LIMIT 10" in sql
    
    def test_ascending(self):
        m = TopN(table="products", select=["name"], order_by="price", n=5, descending=False)
        sql = m.render()
        assert "ORDER BY price ASC LIMIT 5" in sql
    
    def test_with_where(self):
        m = TopN(table="products", select=["name"], order_by="price", n=10, where="category = 'electronics'")
        sql = m.render()
        assert "WHERE category = 'electronics'" in sql


class TestTopNPerGroup:
    def test_requires_window_functions(self):
        m = TopNPerGroup(table="sales", select=["*"], group_by="region", order_by="amount", n=3)
        assert SQLCapability.WINDOW_FUNCTIONS in m.capabilities
        assert SQLCapability.CTE in m.capabilities
    
    def test_sqlite_uses_cte(self):
        m = TopNPerGroup(table="sales", select=["region", "amount"], group_by="region", order_by="amount", n=3)
        sql = m.render(dialect="sqlite")
        assert "WITH ranked AS" in sql
        assert "ROW_NUMBER() OVER" in sql
        assert "_rn <= 3" in sql
    
    def test_bigquery_uses_qualify(self):
        m = TopNPerGroup(table="sales", select=["region", "amount"], group_by="region", order_by="amount", n=3)
        sql = m.render(dialect="bigquery")
        assert "QUALIFY" in sql
        assert "ROW_NUMBER()" in sql


class TestTimeGroupAggregate:
    def test_sqlite_strftime(self):
        m = TimeGroupAggregate(
            table="orders", time_col="order_date", granularity="month",
            aggregations=[("SUM", "amount")]
        )
        sql = m.render(dialect="sqlite")
        assert "strftime('%Y-%m', order_date)" in sql
        assert "SUM(amount) AS amount_sum" in sql
        assert "GROUP BY 1 ORDER BY 1" in sql
    
    def test_postgresql_date_trunc(self):
        m = TimeGroupAggregate(
            table="orders", time_col="order_date", granularity="month",
            aggregations=[("SUM", "amount")]
        )
        sql = m.render(dialect="postgresql")
        assert "DATE_TRUNC('month', order_date)" in sql
    
    def test_bigquery_date_trunc(self):
        m = TimeGroupAggregate(
            table="orders", time_col="order_date", granularity="month",
            aggregations=[("SUM", "amount")]
        )
        sql = m.render(dialect="bigquery")
        assert "DATE_TRUNC(order_date, MONTH)" in sql


class TestExistsFilter:
    def test_exists(self):
        m = ExistsFilter(
            table="customers", select=["name", "email"],
            exists_table="orders", join_condition="customers.id = orders.customer_id"
        )
        sql = m.render()
        assert "SELECT name, email FROM customers" in sql
        assert "WHERE EXISTS" in sql
        assert "SELECT 1 FROM orders" in sql
    
    def test_not_exists(self):
        m = ExistsFilter(
            table="customers", select=["*"],
            exists_table="orders", join_condition="customers.id = orders.customer_id",
            negate=True
        )
        sql = m.render()
        assert "WHERE NOT EXISTS" in sql


class TestRankWindow:
    def test_basic(self):
        m = RankWindow(table="products", select=["name", "sales"], order_by="sales")
        sql = m.render()
        assert "ROW_NUMBER() OVER (ORDER BY sales DESC)" in sql
        assert "AS rank" in sql
    
    def test_with_partition(self):
        m = RankWindow(
            table="products", select=["category", "name", "sales"],
            order_by="sales", partition_by="category"
        )
        sql = m.render()
        assert "PARTITION BY category" in sql
    
    def test_requires_window_functions(self):
        m = RankWindow(table="t", select=["c"], order_by="c")
        assert SQLCapability.WINDOW_FUNCTIONS in m.capabilities


class TestPivotAggregate:
    def test_basic(self):
        m = PivotAggregate(
            table="sales", group_by="region", pivot_col="product",
            pivot_values=["A", "B", "C"], value_col="amount"
        )
        sql = m.render()
        assert "SELECT region" in sql
        assert "CASE WHEN product = 'A' THEN amount END" in sql
        assert "AS A" in sql
        assert "GROUP BY region" in sql
    
    def test_no_special_capabilities(self):
        m = PivotAggregate(
            table="t", group_by="g", pivot_col="p",
            pivot_values=["x"], value_col="v"
        )
        assert m.capabilities == set()


class TestJoinAggregate:
    def test_basic(self):
        m = JoinAggregate(
            main_table="customers", join_table="orders",
            join_on="customers.id = orders.customer_id",
            select=["customers.name"],
            aggregations=[("COUNT", "orders.id"), ("SUM", "orders.amount")]
        )
        sql = m.render()
        assert "SELECT customers.name" in sql
        assert "COUNT(orders.id)" in sql
        assert "SUM(orders.amount)" in sql
        assert "LEFT JOIN orders ON" in sql
        assert "GROUP BY customers.name" in sql
    
    def test_having(self):
        m = JoinAggregate(
            main_table="customers", join_table="orders",
            join_on="customers.id = orders.customer_id",
            select=["customers.name"],
            aggregations=[("COUNT", "orders.id")],
            having="COUNT(orders.id) > 5"
        )
        sql = m.render()
        assert "HAVING COUNT(orders.id) > 5" in sql


class TestCompareToTotal:
    def test_basic(self):
        m = CompareToTotal(table="sales", group_by="region", value_col="amount")
        sql = m.render()
        assert "SUM(amount) AS total" in sql
        assert "SUM(SUM(amount)) OVER ()" in sql
        assert "AS pct_of_total" in sql
    
    def test_requires_window(self):
        m = CompareToTotal(table="t", group_by="g", value_col="v")
        assert SQLCapability.WINDOW_FUNCTIONS in m.capabilities


class TestModuleRegistry:
    def test_get_module(self):
        cls = get_module("count_by_group")
        assert cls == CountByGroup
    
    def test_unknown_module(self):
        with pytest.raises(ValueError, match="Unknown module"):
            get_module("nonexistent")


class TestCapabilityChecking:
    def test_check_capabilities_pass(self):
        modules = [CountByGroup(table="t", group_by=["c"])]
        errors = check_capabilities(modules, set())
        assert errors == []
    
    def test_check_capabilities_fail(self):
        modules = [RankWindow(table="t", select=["c"], order_by="c")]
        errors = check_capabilities(modules, set())
        assert len(errors) == 1
        assert "WINDOW_FUNCTIONS" in errors[0]
    
    def test_dialect_capabilities(self):
        sqlite_caps = get_dialect_capabilities("sqlite")
        assert SQLCapability.CTE in sqlite_caps
        assert SQLCapability.WINDOW_FUNCTIONS in sqlite_caps
        
        bigquery_caps = get_dialect_capabilities("bigquery")
        assert SQLCapability.QUALIFY in bigquery_caps


class TestDialectRendering:
    def test_all_modules_render_for_sqlite(self):
        """Verify all basic modules can render for SQLite."""
        modules = [
            CountByGroup(table="t", group_by=["c"]),
            TopN(table="t", select=["c"], order_by="c", n=10),
            ExistsFilter(table="t", select=["c"], exists_table="t2", join_condition="t.id = t2.id"),
            PivotAggregate(table="t", group_by="g", pivot_col="p", pivot_values=["a"], value_col="v"),
        ]
        for m in modules:
            sql = m.render(dialect="sqlite")
            assert sql  # Non-empty
            assert "SELECT" in sql
