"""Tests for the block system."""

import pytest
from nl2sql.blocks import (
    BlockSignature,
    ColumnInfo,
    GrainSpec,
    TimeSignature,
    BlockTypeError,
    FromBlock,
    FromCTEBlock,
    JoinBlock,
    FilterBlock,
    GroupBlock,
    AggregateBlock,
    SelectBlock,
    OrderBlock,
    LimitBlock,
    DistinctBlock,
    HavingBlock,
    BlockSequence,
    CTEBlock,
    decompose_to_blocks,
)
from nl2sql.blocks.advanced import WindowBlock, WindowSpec
from nl2sql.schema_types import SchemaGraph, Table, Column, SQLType, ForeignKey
from nl2sql.contracts import CTESpec, Spec, SelectExpr, JoinSpec, FilterSpec, OrderSpec
from nl2sql.grain import Entity


@pytest.fixture
def simple_schema() -> SchemaGraph:
    """Create a simple schema for testing."""
    schema = SchemaGraph()
    
    # Customers table
    customers = Table(name="customers")
    customers.columns = {
        "id": Column(name="id", sql_type=SQLType.INTEGER, type_raw="INTEGER", is_primary_key=True),
        "name": Column(name="name", sql_type=SQLType.STRING, type_raw="VARCHAR(100)"),
        "email": Column(name="email", sql_type=SQLType.STRING, type_raw="VARCHAR(100)"),
        "created_at": Column(name="created_at", sql_type=SQLType.DATETIME, type_raw="TIMESTAMP"),
    }
    customers.primary_key = ["id"]
    schema.add_table(customers)
    
    # Orders table
    orders = Table(name="orders")
    orders.columns = {
        "id": Column(name="id", sql_type=SQLType.INTEGER, type_raw="INTEGER", is_primary_key=True),
        "customer_id": Column(name="customer_id", sql_type=SQLType.INTEGER, type_raw="INTEGER"),
        "amount": Column(name="amount", sql_type=SQLType.FLOAT, type_raw="DECIMAL(10,2)"),
        "order_date": Column(name="order_date", sql_type=SQLType.DATE, type_raw="DATE"),
        "status": Column(name="status", sql_type=SQLType.STRING, type_raw="VARCHAR(20)"),
    }
    orders.primary_key = ["id"]
    schema.add_table(orders)
    
    # Products table
    products = Table(name="products")
    products.columns = {
        "id": Column(name="id", sql_type=SQLType.INTEGER, type_raw="INTEGER", is_primary_key=True),
        "name": Column(name="name", sql_type=SQLType.STRING, type_raw="VARCHAR(100)"),
        "price": Column(name="price", sql_type=SQLType.FLOAT, type_raw="DECIMAL(10,2)"),
        "category": Column(name="category", sql_type=SQLType.STRING, type_raw="VARCHAR(50)"),
    }
    products.primary_key = ["id"]
    schema.add_table(products)
    
    # Foreign keys
    schema.add_foreign_key(ForeignKey(
        from_table="orders",
        from_columns=("customer_id",),
        to_table="customers",
        to_columns=("id",),
    ))
    
    return schema


class TestBlockSignature:
    """Tests for BlockSignature."""
    
    def test_empty_signature(self):
        sig = BlockSignature.empty()
        assert len(sig.columns) == 0
        assert sig.grain.is_scalar()
        assert len(sig.tables) == 0
    
    def test_has_column(self):
        sig = BlockSignature(
            columns={
                "customers.id": ColumnInfo("id", SQLType.INTEGER, "customers"),
                "customers.name": ColumnInfo("name", SQLType.STRING, "customers"),
            }
        )
        
        assert sig.has_column("customers.id")
        assert sig.has_column("id")  # Unqualified
        assert sig.has_column("customers.name")
        assert not sig.has_column("email")
    
    def test_get_column(self):
        sig = BlockSignature(
            columns={
                "customers.id": ColumnInfo("id", SQLType.INTEGER, "customers"),
            }
        )
        
        col = sig.get_column("customers.id")
        assert col is not None
        assert col.name == "id"
        assert col.sql_type == SQLType.INTEGER
        
        # Unqualified lookup
        col2 = sig.get_column("id")
        assert col2 is not None


class TestGrainSpec:
    """Tests for GrainSpec."""
    
    def test_scalar_grain(self):
        grain = GrainSpec.scalar()
        assert grain.is_scalar()
        assert str(grain) == "grain=scalar"
    
    def test_entity_grain(self):
        grain = GrainSpec.from_entities(Entity.CUSTOMER)
        assert not grain.is_scalar()
        assert Entity.CUSTOMER in grain.semantic
        assert "CUSTOMER" in str(grain)
    
    def test_union_grain(self):
        g1 = GrainSpec.from_entities(Entity.CUSTOMER)
        g2 = GrainSpec.from_entities(Entity.DATE)
        
        union = g1.union(g2)
        assert Entity.CUSTOMER in union.semantic
        assert Entity.DATE in union.semantic
    
    def test_column_grain(self):
        grain = GrainSpec.from_columns(["customer_id", "order_date"])
        assert "customer_id" in grain.physical
        assert "order_date" in grain.physical


class TestTimeSignature:
    """Tests for TimeSignature."""
    
    def test_timeless(self):
        ts = TimeSignature.timeless()
        assert ts.time_column is None
    
    def test_from_column(self):
        ts = TimeSignature.from_column("order_date", "date")
        assert ts.time_column == "order_date"
        assert ts.granularity == "date"
    
    def test_compatibility(self):
        ts1 = TimeSignature.from_column("date1", "date")
        ts2 = TimeSignature.from_column("date2", "date")
        ts3 = TimeSignature.from_column("month", "month")
        
        ok, _ = ts1.is_compatible_with(ts2)
        assert ok
        
        ok, err = ts1.is_compatible_with(ts3)
        assert not ok
        assert "granularity mismatch" in err


class TestFromBlock:
    """Tests for FromBlock."""
    
    def test_valid_table(self, simple_schema):
        block = FromBlock(table="customers")
        sig = block.transform(BlockSignature.empty(), simple_schema)
        
        assert "customers.id" in sig.columns
        assert "customers.name" in sig.columns
        assert "customers" in sig.tables
    
    def test_invalid_table(self, simple_schema):
        block = FromBlock(table="nonexistent")
        
        with pytest.raises(BlockTypeError) as exc:
            block.transform(BlockSignature.empty(), simple_schema)
        
        assert "does not exist" in str(exc.value)
    
    def test_with_alias(self, simple_schema):
        block = FromBlock(table="customers", alias="c")
        sig = block.transform(BlockSignature.empty(), simple_schema)
        
        assert "c.id" in sig.columns
        assert "c" in sig.tables
    
    def test_render(self):
        block = FromBlock(table="customers")
        assert block.render() == "FROM customers"
        
        block_alias = FromBlock(table="customers", alias="c")
        assert block_alias.render() == "FROM customers AS c"


class TestJoinBlock:
    """Tests for JoinBlock."""
    
    def test_valid_join(self, simple_schema):
        from_block = FromBlock(table="customers")
        input_sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        join_block = JoinBlock(
            table="orders",
            join_type="INNER",
            on_left="customers.id",
            on_right="orders.customer_id",
        )
        output_sig = join_block.transform(input_sig, simple_schema)
        
        assert "customers.id" in output_sig.columns
        assert "orders.id" in output_sig.columns
        assert "customers" in output_sig.tables
        assert "orders" in output_sig.tables
    
    def test_invalid_join_column(self, simple_schema):
        from_block = FromBlock(table="customers")
        input_sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        join_block = JoinBlock(
            table="orders",
            on_left="nonexistent.col",
            on_right="orders.customer_id",
        )
        
        with pytest.raises(BlockTypeError):
            join_block.transform(input_sig, simple_schema)
    
    def test_render(self):
        block = JoinBlock(
            table="orders",
            join_type="LEFT",
            on_left="customers.id",
            on_right="orders.customer_id",
        )
        assert "LEFT JOIN orders" in block.render()
        assert "ON customers.id = orders.customer_id" in block.render()


class TestFilterBlock:
    """Tests for FilterBlock."""
    
    def test_valid_filter(self, simple_schema):
        from_block = FromBlock(table="customers")
        input_sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        filter_block = FilterBlock(
            column="customers.name",
            op="=",
            value="John",
        )
        output_sig = filter_block.transform(input_sig, simple_schema)
        
        # Filter doesn't change signature
        assert output_sig.columns == input_sig.columns
    
    def test_invalid_filter_column(self, simple_schema):
        from_block = FromBlock(table="customers")
        input_sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        filter_block = FilterBlock(
            column="nonexistent",
            op="=",
            value="X",
        )
        
        with pytest.raises(BlockTypeError):
            filter_block.transform(input_sig, simple_schema)
    
    def test_render_literal(self):
        block = FilterBlock(column="name", op="=", value="John")
        assert block.render() == "name = 'John'"
        
        block_num = FilterBlock(column="age", op=">", value="25")
        assert block_num.render() == "age > 25"
    
    def test_render_null(self):
        block = FilterBlock(column="email", op="IS NULL", value="")
        assert block.render() == "email IS NULL"


class TestGroupBlock:
    """Tests for GroupBlock."""
    
    def test_group_changes_grain(self, simple_schema):
        from_block = FromBlock(table="orders")
        input_sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        group_block = GroupBlock(columns=["orders.customer_id"])
        output_sig = group_block.transform(input_sig, simple_schema)
        
        # Grain should change
        assert "orders.customer_id" in output_sig.grain.physical
        
        # Columns should be marked as grouped
        col = output_sig.get_column("orders.customer_id")
        assert col.is_grouped
    
    def test_empty_group_fails(self, simple_schema):
        from_block = FromBlock(table="orders")
        input_sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        group_block = GroupBlock(columns=[])
        
        with pytest.raises(BlockTypeError):
            group_block.transform(input_sig, simple_schema)
    
    def test_render(self):
        block = GroupBlock(columns=["customer_id", "order_date"])
        assert block.render() == "GROUP BY customer_id, order_date"


class TestAggregateBlock:
    """Tests for AggregateBlock."""
    
    def test_count_star(self, simple_schema):
        from_block = FromBlock(table="orders")
        group_block = GroupBlock(columns=["orders.customer_id"])
        
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        sig = group_block.transform(sig, simple_schema)
        
        agg_block = AggregateBlock(aggregations=[("COUNT", "*", "order_count")])
        output_sig = agg_block.transform(sig, simple_schema)
        
        assert "order_count" in output_sig.columns
        assert output_sig.columns["order_count"].is_aggregated
    
    def test_sum_column(self, simple_schema):
        from_block = FromBlock(table="orders")
        group_block = GroupBlock(columns=["orders.customer_id"])
        
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        sig = group_block.transform(sig, simple_schema)
        
        agg_block = AggregateBlock(aggregations=[("SUM", "orders.amount", "total")])
        output_sig = agg_block.transform(sig, simple_schema)
        
        assert "total" in output_sig.columns
        assert output_sig.columns["total"].sql_type == SQLType.FLOAT
    
    def test_render(self):
        block = AggregateBlock(aggregations=[
            ("COUNT", "*", "cnt"),
            ("SUM", "amount", "total"),
        ])
        rendered = block.render()
        assert "COUNT(*) AS cnt" in rendered
        assert "SUM(amount) AS total" in rendered


class TestSelectBlock:
    """Tests for SelectBlock."""
    
    def test_select_valid_columns(self, simple_schema):
        from_block = FromBlock(table="customers")
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        select_block = SelectBlock(columns=["customers.id", "customers.name"])
        output_sig = select_block.transform(sig, simple_schema)
        
        assert "customers.id" in output_sig.columns
        assert "customers.name" in output_sig.columns
        assert "customers.email" not in output_sig.columns
    
    def test_select_star(self, simple_schema):
        from_block = FromBlock(table="customers")
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        select_block = SelectBlock(columns=["*"])
        output_sig = select_block.transform(sig, simple_schema)
        
        assert len(output_sig.columns) == len(sig.columns)
    
    def test_select_after_group_requires_aggregated(self, simple_schema):
        from_block = FromBlock(table="orders")
        group_block = GroupBlock(columns=["orders.customer_id"])
        agg_block = AggregateBlock(aggregations=[("COUNT", "*", "cnt")])
        
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        sig = group_block.transform(sig, simple_schema)
        sig = agg_block.transform(sig, simple_schema)
        
        # Valid: grouped column and aggregate
        select_ok = SelectBlock(columns=["orders.customer_id", "cnt"])
        select_ok.transform(sig, simple_schema)  # Should not raise
        
        # Invalid: non-grouped, non-aggregated column
        select_bad = SelectBlock(columns=["orders.amount"])
        with pytest.raises(BlockTypeError) as exc:
            select_bad.transform(sig, simple_schema)
        assert "not in GROUP BY" in str(exc.value)
    
    def test_render(self):
        block = SelectBlock(
            columns=["id", "name"],
            aliases=[None, "customer_name"],
        )
        assert block.render() == "SELECT id, name AS customer_name"


class TestOrderBlock:
    """Tests for OrderBlock."""
    
    def test_valid_order(self, simple_schema):
        from_block = FromBlock(table="customers")
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        order_block = OrderBlock(columns=["customers.name"], directions=["DESC"])
        output_sig = order_block.transform(sig, simple_schema)
        
        # Order doesn't change signature
        assert output_sig.columns == sig.columns
    
    def test_invalid_order_column(self, simple_schema):
        from_block = FromBlock(table="customers")
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        order_block = OrderBlock(columns=["nonexistent"])
        
        with pytest.raises(BlockTypeError):
            order_block.transform(sig, simple_schema)
    
    def test_render(self):
        block = OrderBlock(
            columns=["amount", "date"],
            directions=["DESC", "ASC"],
            nulls=[None, "LAST"],
        )
        assert block.render() == "ORDER BY amount DESC, date ASC NULLS LAST"


class TestLimitBlock:
    """Tests for LimitBlock."""
    
    def test_valid_limit(self, simple_schema):
        from_block = FromBlock(table="customers")
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        limit_block = LimitBlock(limit=10)
        output_sig = limit_block.transform(sig, simple_schema)
        
        assert output_sig.columns == sig.columns
    
    def test_negative_limit_fails(self, simple_schema):
        from_block = FromBlock(table="customers")
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        limit_block = LimitBlock(limit=-5)
        
        with pytest.raises(BlockTypeError):
            limit_block.transform(sig, simple_schema)
    
    def test_render(self):
        block = LimitBlock(limit=10)
        assert block.render() == "LIMIT 10"
        
        block_offset = LimitBlock(limit=10, offset=20)
        assert block_offset.render() == "LIMIT 10 OFFSET 20"


class TestDistinctBlock:
    """Tests for DistinctBlock."""
    
    def test_distinct_changes_grain(self, simple_schema):
        from_block = FromBlock(table="customers")
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        distinct_block = DistinctBlock()
        output_sig = distinct_block.transform(sig, simple_schema)
        
        # All columns become part of grain
        for col in output_sig.columns:
            assert output_sig.grain.contains_column(col)
    
    def test_render(self):
        block = DistinctBlock()
        assert block.render() == "DISTINCT"


class TestHavingBlock:
    """Tests for HavingBlock."""
    
    def test_having_requires_aggregated(self, simple_schema):
        from_block = FromBlock(table="orders")
        group_block = GroupBlock(columns=["orders.customer_id"])
        agg_block = AggregateBlock(aggregations=[("COUNT", "*", "cnt")])
        
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        sig = group_block.transform(sig, simple_schema)
        sig = agg_block.transform(sig, simple_schema)
        
        # Valid: filter on aggregate
        having_ok = HavingBlock(column="cnt", op=">", value="5")
        having_ok.transform(sig, simple_schema)  # Should not raise
        
        # Invalid: filter on non-aggregated column
        having_bad = HavingBlock(column="orders.amount", op=">", value="100")
        with pytest.raises(BlockTypeError):
            having_bad.transform(sig, simple_schema)
    
    def test_render(self):
        block = HavingBlock(column="cnt", op=">", value="10")
        assert block.render() == "HAVING cnt > 10"


class TestWindowBlock:
    """Tests for WindowBlock."""
    
    def test_row_number(self, simple_schema):
        from_block = FromBlock(table="orders")
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        window_block = WindowBlock(
            func="ROW_NUMBER",
            alias="rn",
            spec=WindowSpec(
                partition_by=["orders.customer_id"],
                order_by=["orders.order_date"],
                order_directions=["DESC"],
            ),
        )
        output_sig = window_block.transform(sig, simple_schema)
        
        assert "rn" in output_sig.columns
        assert output_sig.columns["rn"].sql_type == SQLType.INTEGER
        # Grain unchanged - window doesn't aggregate
        assert output_sig.grain == sig.grain
    
    def test_invalid_partition_column(self, simple_schema):
        from_block = FromBlock(table="orders")
        sig = from_block.transform(BlockSignature.empty(), simple_schema)
        
        window_block = WindowBlock(
            func="ROW_NUMBER",
            spec=WindowSpec(partition_by=["nonexistent"]),
        )
        
        with pytest.raises(BlockTypeError):
            window_block.transform(sig, simple_schema)
    
    def test_render(self):
        block = WindowBlock(
            func="ROW_NUMBER",
            alias="rn",
            spec=WindowSpec(
                partition_by=["customer_id"],
                order_by=["order_date"],
                order_directions=["DESC"],
            ),
        )
        rendered = block.render()
        assert "ROW_NUMBER()" in rendered
        assert "PARTITION BY customer_id" in rendered
        assert "ORDER BY order_date DESC" in rendered


class TestBlockSequence:
    """Tests for BlockSequence."""
    
    def test_simple_sequence(self, simple_schema):
        seq = BlockSequence(schema=simple_schema)
        seq.add(FromBlock(table="customers"))
        seq.add(SelectBlock(columns=["customers.id", "customers.name"]))
        
        sig = seq.type_check()
        assert "customers.id" in sig.columns
    
    def test_sequence_type_error(self, simple_schema):
        seq = BlockSequence(schema=simple_schema)
        seq.add(FromBlock(table="customers"))
        seq.add(FilterBlock(column="nonexistent", op="=", value="X"))
        
        with pytest.raises(BlockTypeError):
            seq.type_check()
    
    def test_validate_all(self, simple_schema):
        seq = BlockSequence(schema=simple_schema)
        seq.add(FromBlock(table="customers"))
        seq.add(FilterBlock(column="bad1", op="=", value="X"))
        seq.add(FilterBlock(column="bad2", op="=", value="Y"))
        
        errors = seq.validate_all()
        assert len(errors) >= 2
    
    def test_render_simple(self, simple_schema):
        seq = BlockSequence(schema=simple_schema)
        seq.add(FromBlock(table="customers"))
        seq.add(FilterBlock(column="customers.name", op="=", value="John"))
        seq.add(SelectBlock(columns=["customers.id", "customers.name"]))
        seq.add(OrderBlock(columns=["customers.name"]))
        seq.add(LimitBlock(limit=10))
        
        sql = seq.render()
        assert "SELECT" in sql
        assert "FROM customers" in sql
        assert "WHERE" in sql
        assert "ORDER BY" in sql
        assert "LIMIT 10" in sql


class TestDecomposeToBlocks:
    """Tests for decompose_to_blocks."""
    
    def test_simple_select(self, simple_schema):
        spec = Spec(
            select=[
                SelectExpr(column="customers.id"),
                SelectExpr(column="customers.name"),
            ],
            from_tables=["customers"],
        )
        
        seq = decompose_to_blocks(spec, simple_schema)
        sig = seq.type_check()
        
        assert "customers.id" in sig.columns
    
    def test_with_aggregation(self, simple_schema):
        spec = Spec(
            select=[
                SelectExpr(column="orders.customer_id"),
                SelectExpr(column="orders.amount", aggregation="SUM", alias="total"),
            ],
            from_tables=["orders"],
            group_by=["orders.customer_id"],
        )
        
        seq = decompose_to_blocks(spec, simple_schema)
        sig = seq.type_check()
        
        assert "total" in sig.columns
    
    def test_with_join(self, simple_schema):
        spec = Spec(
            select=[
                SelectExpr(column="customers.name"),
                SelectExpr(column="orders.amount"),
            ],
            from_tables=["customers"],
            joins=[
                JoinSpec(
                    table="orders",
                    join_type="LEFT",
                    on_left="customers.id",
                    on_right="orders.customer_id",
                ),
            ],
        )
        
        seq = decompose_to_blocks(spec, simple_schema)
        sig = seq.type_check()
        
        assert "customers.name" in sig.columns
        assert "orders.amount" in sig.columns
    
    def test_with_all_clauses(self, simple_schema):
        spec = Spec(
            select=[
                SelectExpr(column="orders.customer_id"),
                SelectExpr(column="*", aggregation="COUNT", alias="order_count"),
            ],
            from_tables=["orders"],
            where=[
                FilterSpec(column="orders.status", op="=", value="completed"),
            ],
            group_by=["orders.customer_id"],
            having=[
                FilterSpec(column="order_count", op=">", value="5"),
            ],
            order_by=[
                OrderSpec(column="order_count", direction="DESC"),
            ],
            limit=10,
        )
        
        seq = decompose_to_blocks(spec, simple_schema)
        sql = seq.render()
        
        assert "GROUP BY" in sql
        assert "HAVING" in sql
        assert "ORDER BY" in sql
        assert "LIMIT 10" in sql

    def test_preserves_offset(self, simple_schema):
        spec = Spec(
            select=[SelectExpr(column="orders.customer_id")],
            from_tables=["orders"],
            order_by=[OrderSpec(column="orders.order_date", direction="DESC")],
            limit=1,
            offset=2,
        )

        seq = decompose_to_blocks(spec, simple_schema)
        sql = seq.render()

        assert "LIMIT 1 OFFSET 2" in sql

    def test_main_query_can_reference_cte(self, simple_schema):
        cte_spec = Spec(
            select=[
                SelectExpr(column="orders.customer_id"),
                SelectExpr(column="orders.amount", aggregation="SUM", alias="total_amount"),
            ],
            from_tables=["orders"],
            group_by=["orders.customer_id"],
        )
        spec = Spec(
            select=[SelectExpr(column="customer_totals.customer_id"), SelectExpr(column="customer_totals.total_amount")],
            from_tables=["customer_totals"],
            ctes=[CTESpec(name="customer_totals", spec=cte_spec)],
        )

        seq = decompose_to_blocks(spec, simple_schema)
        sig = seq.type_check()
        sql = seq.render()

        assert "customer_totals.customer_id" in sig.columns
        assert "customer_totals.total_amount" in sig.columns
        assert "WITH customer_totals AS" in sql
        assert "FROM customer_totals" in sql

    def test_cte_can_reference_previous_cte(self, simple_schema):
        base_cte = CTESpec(
            name="customer_totals",
            spec=Spec(
                select=[
                    SelectExpr(column="orders.customer_id"),
                    SelectExpr(column="orders.amount", aggregation="SUM", alias="total_amount"),
                ],
                from_tables=["orders"],
                group_by=["orders.customer_id"],
            ),
        )
        filtered_cte = CTESpec(
            name="high_value_customers",
            spec=Spec(
                select=[
                    SelectExpr(column="customer_totals.customer_id"),
                    SelectExpr(column="customer_totals.total_amount"),
                ],
                from_tables=["customer_totals"],
                where=[FilterSpec(column="customer_totals.total_amount", op=">", value="100")],
            ),
        )
        spec = Spec(
            select=[SelectExpr(column="high_value_customers.customer_id")],
            from_tables=["high_value_customers"],
            ctes=[base_cte, filtered_cte],
        )

        seq = decompose_to_blocks(spec, simple_schema)
        sig = seq.type_check()

        assert "high_value_customers.customer_id" in sig.columns


class TestCTEBlock:
    """Tests for CTEBlock."""
    
    def test_cte_type_check(self, simple_schema):
        cte = CTEBlock(
            name="active_customers",
            blocks=[
                FromBlock(table="customers"),
                FilterBlock(column="customers.name", op="IS NOT NULL", value=""),
                SelectBlock(columns=["customers.id", "customers.name"]),
            ],
        )
        
        sig = cte.type_check(simple_schema)
        assert "customers.id" in sig.columns
    
    def test_cte_render(self, simple_schema):
        cte = CTEBlock(
            name="active_customers",
            blocks=[
                FromBlock(table="customers"),
                SelectBlock(columns=["customers.id"]),
            ],
        )
        
        rendered = cte.render()
        assert "active_customers AS" in rendered


class TestBlockChaining:
    """Test >> operator for block chaining."""
    
    def test_chain_two_blocks(self):
        from_block = FromBlock(table="customers")
        select_block = SelectBlock(columns=["id"])
        
        pair = from_block >> select_block
        blocks = pair.to_list()
        
        assert len(blocks) == 2
        assert blocks[0] == from_block
        assert blocks[1] == select_block
    
    def test_chain_multiple_blocks(self):
        blocks_list = (
            FromBlock(table="customers") >>
            FilterBlock(column="id", op=">", value="0") >>
            SelectBlock(columns=["id"])
        ).to_list()
        
        assert len(blocks_list) == 3
        assert isinstance(blocks_list[0], FromBlock)
        assert isinstance(blocks_list[1], FilterBlock)
        assert isinstance(blocks_list[2], SelectBlock)


class TestFromCTEBlock:
    """Tests for FromCTEBlock - referencing CTEs."""
    
    def test_from_cte_with_signature(self, simple_schema):
        # Create a mock CTE signature
        cte_signature = BlockSignature(
            columns={
                "customer_stats.customer_id": ColumnInfo("customer_id", SQLType.INTEGER, "customer_stats"),
                "customer_stats.total": ColumnInfo("total", SQLType.FLOAT, "customer_stats", is_aggregated=True),
            },
            grain=GrainSpec.from_columns(["customer_id"]),
            tables=frozenset({"customer_stats"}),
        )
        
        block = FromCTEBlock(
            cte_name="customer_stats",
            cte_signature=cte_signature,
        )
        
        sig = block.transform(BlockSignature.empty(), simple_schema)
        
        assert "customer_stats.customer_id" in sig.columns
        assert "customer_stats.total" in sig.columns
        assert "customer_stats" in sig.tables
    
    def test_from_cte_with_alias(self, simple_schema):
        cte_signature = BlockSignature(
            columns={
                "cte.id": ColumnInfo("id", SQLType.INTEGER, "cte"),
            },
            tables=frozenset({"cte"}),
        )
        
        block = FromCTEBlock(
            cte_name="my_cte",
            alias="cs",
            cte_signature=cte_signature,
        )
        
        sig = block.transform(BlockSignature.empty(), simple_schema)
        
        assert "cs.id" in sig.columns
        assert "cs" in sig.tables
    
    def test_from_cte_without_signature_fails(self, simple_schema):
        block = FromCTEBlock(cte_name="undefined_cte")
        
        with pytest.raises(BlockTypeError) as exc:
            block.transform(BlockSignature.empty(), simple_schema)
        
        assert "signature not provided" in str(exc.value)
    
    def test_from_cte_render(self):
        block = FromCTEBlock(cte_name="my_cte")
        assert block.render() == "FROM my_cte"
        
        block_alias = FromCTEBlock(cte_name="my_cte", alias="m")
        assert block_alias.render() == "FROM my_cte AS m"
    
    def test_cte_preserves_aggregation_info(self, simple_schema):
        """Ensure aggregation metadata flows through CTE references."""
        cte_signature = BlockSignature(
            columns={
                "stats.count": ColumnInfo("count", SQLType.INTEGER, "stats", is_aggregated=True),
                "stats.group_col": ColumnInfo("group_col", SQLType.STRING, "stats", is_grouped=True),
            },
            grain=GrainSpec.from_columns(["group_col"]),
        )
        
        block = FromCTEBlock(
            cte_name="stats",
            cte_signature=cte_signature,
        )
        
        sig = block.transform(BlockSignature.empty(), simple_schema)
        
        count_col = sig.get_column("stats.count")
        assert count_col is not None
        assert count_col.is_aggregated
        
        group_col = sig.get_column("stats.group_col")
        assert group_col is not None
        assert group_col.is_grouped


class TestBlockSignatureMutationSafety:
    """Tests to verify BlockSignature doesn't allow accidental mutation."""
    
    def test_with_columns_creates_copy(self):
        original_cols = {
            "a": ColumnInfo("a", SQLType.INTEGER),
        }
        sig1 = BlockSignature(columns=original_cols)
        sig2 = sig1.with_columns({"b": ColumnInfo("b", SQLType.STRING)})
        
        # Modifying sig2's columns shouldn't affect sig1
        assert "a" in sig1.columns
        assert "a" not in sig2.columns
        assert "b" in sig2.columns
    
    def test_with_grain_creates_copy(self):
        sig1 = BlockSignature(
            columns={"a": ColumnInfo("a", SQLType.INTEGER)},
        )
        sig2 = sig1.with_grain(GrainSpec.from_columns(["x"]))
        
        # Modifying sig2's columns shouldn't affect sig1
        sig2.columns["b"] = ColumnInfo("b", SQLType.STRING)  # Mutate sig2
        
        assert "b" not in sig1.columns  # sig1 unchanged
    
    def test_merge_columns_creates_copy(self):
        sig1 = BlockSignature(columns={"a": ColumnInfo("a", SQLType.INTEGER)})
        sig2 = BlockSignature(columns={"b": ColumnInfo("b", SQLType.STRING)})
        
        merged = sig1.merge_columns(sig2)
        
        # Mutating merged shouldn't affect originals
        merged["c"] = ColumnInfo("c", SQLType.FLOAT)
        
        assert "c" not in sig1.columns
        assert "c" not in sig2.columns
