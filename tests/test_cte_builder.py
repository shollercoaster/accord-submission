"""Tests for CTE builder and query decomposition."""


from nl2sql.contracts import CTESpec, FilterSpec, SelectExpr, Spec
from nl2sql.cte_builder import (
    CTEChain,
    QueryDecomposer,
    compare_periods_cte,
    deduplicate_cte,
    pivot_cte,
    running_total_cte,
    top_n_per_group_cte,
)


class TestCTEChain:
    def test_empty_chain(self):
        chain = CTEChain()
        assert chain.render() == ""
    
    def test_final_only(self):
        chain = CTEChain()
        chain.set_final(Spec(
            select=[SelectExpr(column="*")],
            from_tables=["users"],
        ))
        sql = chain.render()
        assert "SELECT *" in sql
        assert "FROM users" in sql
        assert "WITH" not in sql
    
    def test_single_cte(self):
        chain = CTEChain()
        chain.add_cte("filtered", raw_sql="SELECT * FROM orders WHERE amount > 100")
        chain.set_final(Spec(
            select=[SelectExpr(column="*")],
            from_tables=["filtered"],
        ))
        sql = chain.render()
        assert "WITH filtered AS" in sql
        assert "amount > 100" in sql
        assert sql.count("SELECT") == 2  # CTE + final
    
    def test_multiple_ctes(self):
        chain = CTEChain()
        chain.add_cte("cte1", raw_sql="SELECT id FROM a")
        chain.add_cte("cte2", raw_sql="SELECT id FROM b")
        chain.set_final(Spec(
            select=[SelectExpr(column="*")],
            from_tables=["cte1", "cte2"],
        ))
        sql = chain.render()
        assert "cte1 AS" in sql
        assert "cte2 AS" in sql
        assert "," in sql  # CTEs separated by comma
    
    def test_cte_with_columns(self):
        chain = CTEChain()
        chain.add_cte("totals", raw_sql="SELECT region, SUM(amount) FROM sales GROUP BY region",
                     columns=["region", "total"])
        chain.set_final(Spec(
            select=[SelectExpr(column="*")],
            from_tables=["totals"],
        ))
        sql = chain.render()
        assert "totals(region, total) AS" in sql
    
    def test_recursive_cte(self):
        # Recursive CTE for hierarchical data
        cte = CTESpec(
            name="hierarchy",
            raw_sql="SELECT id, parent_id, 1 AS level FROM org WHERE parent_id IS NULL "
                   "UNION ALL SELECT o.id, o.parent_id, h.level + 1 FROM org o JOIN hierarchy h ON o.parent_id = h.id",
            recursive=True,
        )
        chain = CTEChain(ctes=[cte])
        chain.set_final(Spec(
            select=[SelectExpr(column="*")],
            from_tables=["hierarchy"],
        ))
        sql = chain.render()
        assert "WITH RECURSIVE" in sql


class TestCTESpec:
    def test_from_spec(self):
        inner_spec = Spec(
            select=[SelectExpr(column="id"), SelectExpr(column="name")],
            from_tables=["users"],
            where=[FilterSpec(column="active", op="=", value="1")],
        )
        chain = CTEChain()
        chain.add_cte("active_users", spec=inner_spec)
        chain.set_final(Spec(
            select=[SelectExpr(column="*")],
            from_tables=["active_users"],
        ))
        sql = chain.render()
        assert "active_users AS" in sql
        assert "active = 1" in sql


class TestTopNPerGroupCTE:
    def test_basic(self):
        chain = top_n_per_group_cte(
            table="sales",
            select_cols=["region", "product", "amount"],
            partition_col="region",
            order_col="amount",
            n=3,
        )
        sql = chain.render()
        assert "WITH ranked AS" in sql
        assert "ROW_NUMBER() OVER" in sql
        assert "PARTITION BY region" in sql
        assert "ORDER BY amount DESC" in sql
        assert "_rn <= 3" in sql
    
    def test_ascending(self):
        chain = top_n_per_group_cte(
            table="products",
            select_cols=["category", "name", "price"],
            partition_col="category",
            order_col="price",
            n=5,
            descending=False,
        )
        sql = chain.render()
        assert "ORDER BY price ASC" in sql


class TestRunningTotalCTE:
    def test_basic(self):
        chain = running_total_cte(
            table="transactions",
            partition_col="account_id",
            order_col="txn_date",
            sum_col="amount",
        )
        sql = chain.render()
        assert "SUM(amount) OVER" in sql
        assert "PARTITION BY account_id" in sql
        assert "ORDER BY txn_date" in sql
        assert "running_total" in sql


class TestDeduplicateCTE:
    def test_keep_first(self):
        chain = deduplicate_cte(
            table="events",
            partition_cols=["user_id", "event_type"],
            order_col="timestamp",
            keep="first",
        )
        sql = chain.render()
        assert "ROW_NUMBER() OVER" in sql
        assert "PARTITION BY user_id, event_type" in sql
        assert "ORDER BY timestamp ASC" in sql
        assert "_rn = 1" in sql
    
    def test_keep_last(self):
        chain = deduplicate_cte(
            table="events",
            partition_cols=["user_id"],
            order_col="timestamp",
            keep="last",
        )
        sql = chain.render()
        assert "ORDER BY timestamp DESC" in sql


class TestPivotCTE:
    def test_basic(self):
        chain = pivot_cte(
            table="sales",
            row_col="region",
            pivot_col="product",
            value_col="amount",
            pivot_values=["ProductA", "ProductB", "ProductC"],
        )
        sql = chain.render()
        assert "CASE WHEN product = 'ProductA'" in sql
        assert "AS ProductA" in sql
        assert "GROUP BY region" in sql
    
    def test_special_characters_in_values(self):
        chain = pivot_cte(
            table="data",
            row_col="category",
            pivot_col="status",
            value_col="count",
            pivot_values=["In-Progress", "Not Started"],
        )
        sql = chain.render()
        # Special chars should be sanitized in aliases
        assert "AS In_Progress" in sql
        assert "AS Not_Started" in sql


class TestComparePeriodsCTE:
    def test_basic(self):
        chain = compare_periods_cte(
            table="sales",
            time_col="month",
            value_col="revenue",
            group_cols=["region", "product"],
            current_period="2024-01",
            previous_period="2023-01",
        )
        sql = chain.render()
        assert "current_period AS" in sql
        assert "previous_period AS" in sql
        assert "month = '2024-01'" in sql
        assert "month = '2023-01'" in sql
        assert "prev_value" in sql
        assert "diff" in sql


class TestQueryDecomposer:
    def test_simple_spec_no_decomposition(self):
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["users"],
        )
        decomposer = QueryDecomposer()
        chain = decomposer.decompose(spec)
        # Simple query should not be decomposed
        assert len(chain.ctes) == 0
        assert chain.final_spec == spec


class TestDialectRendering:
    def test_postgres_materialized_hint(self):
        cte = CTESpec(
            name="expensive",
            raw_sql="SELECT * FROM big_table WHERE complex_condition",
            materialized=True,
        )
        chain = CTEChain(ctes=[cte])
        chain.set_final(Spec(
            select=[SelectExpr(column="*")],
            from_tables=["expensive"],
        ))
        
        # PostgreSQL should show MATERIALIZED
        sql_pg = chain.render(dialect="postgresql")
        assert "MATERIALIZED" in sql_pg
        
        # SQLite should not
        sql_sqlite = chain.render(dialect="sqlite")
        assert "MATERIALIZED" not in sql_sqlite
