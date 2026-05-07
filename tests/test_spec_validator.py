"""Tests for spec_validator."""

import pytest
from nl2sql.schema_types import parse_ddl
from nl2sql.spec_validator import SpecValidator, validate_spec
from nl2sql.contracts import Spec, SelectExpr, JoinSpec, FilterSpec


@pytest.fixture
def schema():
    ddl = """
    CREATE TABLE customers (
        customer_id INT PRIMARY KEY,
        name VARCHAR(100),
        country VARCHAR(50)
    );
    
    CREATE TABLE orders (
        order_id INT PRIMARY KEY,
        customer_id INT REFERENCES customers(customer_id),
        order_date DATE,
        amount DECIMAL(10,2),
        status VARCHAR(20)
    );
    
    CREATE TABLE order_items (
        item_id INT PRIMARY KEY,
        order_id INT REFERENCES orders(order_id),
        product_id INT REFERENCES products(product_id),
        quantity INT,
        price DECIMAL(10,2)
    );
    
    CREATE TABLE products (
        product_id INT PRIMARY KEY,
        name VARCHAR(100),
        category VARCHAR(50),
        price DECIMAL(10,2)
    );
    """
    return parse_ddl(ddl)


@pytest.fixture
def validator(schema):
    return SpecValidator(schema)


class TestTableValidation:
    def test_valid_tables(self, validator):
        spec = Spec(
            select=[SelectExpr(column="name")],
            from_tables=["customers"],
        )
        result = validator.validate(spec)
        assert not any(e.category == "table" for e in result.errors)
    
    def test_invalid_table(self, validator):
        spec = Spec(
            select=[SelectExpr(column="name")],
            from_tables=["nonexistent"],
        )
        result = validator.validate(spec)
        assert not result.valid
        assert any("nonexistent" in e.message and e.category == "table" for e in result.errors)


class TestColumnValidation:
    def test_valid_column(self, validator):
        spec = Spec(
            select=[SelectExpr(column="customers.name")],
            from_tables=["customers"],
        )
        result = validator.validate(spec)
        assert not any(e.category == "column" for e in result.errors)
    
    def test_invalid_column(self, validator):
        spec = Spec(
            select=[SelectExpr(column="customers.nonexistent")],
            from_tables=["customers"],
        )
        result = validator.validate(spec)
        assert any("nonexistent" in e.message and e.category == "column" for e in result.errors)
    
    def test_column_without_table_prefix(self, validator):
        spec = Spec(
            select=[SelectExpr(column="name")],
            from_tables=["customers"],
        )
        result = validator.validate(spec)
        # Should find 'name' in customers
        assert not any(e.category == "column" for e in result.errors)


class TestJoinValidation:
    def test_valid_fk_join(self, validator):
        spec = Spec(
            select=[SelectExpr(column="customers.name"), SelectExpr(column="orders.amount")],
            from_tables=["customers"],
            joins=[JoinSpec(
                table="orders",
                on_left="customers.customer_id",
                on_right="orders.customer_id",
            )],
        )
        result = validator.validate(spec)
        assert not any(e.category == "join" and e.severity == "error" for e in result.errors)
    
    def test_invalid_join_columns(self, validator):
        spec = Spec(
            select=[SelectExpr(column="customers.name")],
            from_tables=["customers"],
            joins=[JoinSpec(
                table="orders",
                on_left="customers.customer_id",
                on_right="orders.order_id",  # Wrong column!
            )],
        )
        result = validator.validate(spec)
        # Should warn about non-FK join
        assert any(e.category == "join" for e in result.errors + result.warnings)
    
    def test_missing_join(self, validator):
        spec = Spec(
            select=[
                SelectExpr(column="customers.name"),
                SelectExpr(column="orders.amount"),  # orders not joined!
            ],
            from_tables=["customers"],
            joins=[],
        )
        result = validator.validate(spec)
        assert any("orders" in e.message for e in result.errors)


class TestTypeValidation:
    def test_valid_aggregation(self, validator):
        spec = Spec(
            select=[SelectExpr(column="amount", aggregation="SUM")],
            from_tables=["orders"],
        )
        result = validator.validate(spec)
        assert not any(e.category == "type" for e in result.errors)
    
    def test_invalid_sum_on_string(self, validator):
        spec = Spec(
            select=[SelectExpr(column="status", aggregation="SUM")],
            from_tables=["orders"],
        )
        result = validator.validate(spec)
        assert any("SUM requires numeric" in e.message for e in result.errors)
    
    def test_valid_filter(self, validator):
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["orders"],
            where=[FilterSpec(column="amount", op=">", value="100")],
        )
        result = validator.validate(spec)
        assert not any(e.category == "type" for e in result.errors)
    
    def test_invalid_filter_type_mismatch(self, validator):
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["orders"],
            where=[FilterSpec(column="amount", op=">", value="'text'")],
        )
        result = validator.validate(spec)
        assert any("Cannot compare" in e.message for e in result.errors)


class TestGrainValidation:
    def test_scalar_grain(self, validator):
        spec = Spec(
            select=[SelectExpr(column="*", aggregation="COUNT")],
            from_tables=["orders"],
        )
        result = validator.validate(spec)
        assert result.inferred_grain.is_scalar
    
    def test_group_by_grain(self, validator):
        spec = Spec(
            select=[
                SelectExpr(column="customer_id"),
                SelectExpr(column="amount", aggregation="SUM"),
            ],
            from_tables=["orders"],
            group_by=["customer_id"],
        )
        result = validator.validate(spec)
        assert "customer_id" in result.inferred_grain.columns
    
    def test_row_level_grain(self, validator):
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["orders"],
        )
        result = validator.validate(spec)
        assert result.inferred_grain.is_row_level
    
    def test_missing_group_by(self, validator):
        spec = Spec(
            select=[
                SelectExpr(column="customer_id"),  # Not aggregated, not in GROUP BY
                SelectExpr(column="amount", aggregation="SUM"),
            ],
            from_tables=["orders"],
            # No GROUP BY!
        )
        result = validator.validate(spec)
        assert any("must be aggregated or in GROUP BY" in e.message for e in result.errors)
    
    def test_column_not_in_group_by(self, validator):
        spec = Spec(
            select=[
                SelectExpr(column="customer_id"),
                SelectExpr(column="status"),  # Not in GROUP BY!
                SelectExpr(column="amount", aggregation="SUM"),
            ],
            from_tables=["orders"],
            group_by=["customer_id"],
        )
        result = validator.validate(spec)
        assert any("status" in e.message and "GROUP BY" in e.message for e in result.errors)


class TestSuggestJoins:
    def test_suggest_missing_join(self, validator):
        spec = Spec(
            select=[
                SelectExpr(column="customers.name"),
                SelectExpr(column="orders.amount"),
            ],
            from_tables=["customers"],
            joins=[],
        )
        result = validator.validate(spec)
        assert len(result.suggested_joins) > 0
        assert any(j.table.lower() == "orders" for j in result.suggested_joins)


class TestConvenienceFunction:
    def test_validate_spec(self, schema):
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["customers"],
        )
        result = validate_spec(spec, schema)
        assert result.valid


# ----------------------------------------------------------------------
# Function-expression validation
#
# These tests use synthetic schemas (events.dt, t.col, sales.amount...) and
# never reference any benchmark database names. The point is to verify that
# the validator extracts inner column references from SQL expressions
# instead of treating the whole expression as an opaque column name.
# ----------------------------------------------------------------------

from nl2sql.contracts import OrderSpec  # noqa: E402
from nl2sql.spec_validator import _extract_column_refs  # noqa: E402


@pytest.fixture
def synthetic_schema():
    ddl = """
    CREATE TABLE events (
        id INT PRIMARY KEY,
        dt VARCHAR(20),
        kind VARCHAR(50)
    );
    CREATE TABLE t (
        id INT PRIMARY KEY,
        col VARCHAR(50),
        x DECIMAL(10,2),
        y INT
    );
    CREATE TABLE sales (
        id INT PRIMARY KEY,
        amount DECIMAL(10,2),
        sale_date DATE
    );
    """
    return parse_ddl(ddl)


@pytest.fixture
def synthetic_validator(synthetic_schema):
    return SpecValidator(synthetic_schema)


class TestExtractColumnRefs:
    def test_substr_extracts_qualified_ref(self):
        refs = _extract_column_refs("SUBSTR(t.col, 1, 4)")
        assert refs == [("t", "col")]

    def test_strftime_extracts_only_column(self):
        refs = _extract_column_refs("strftime('%Y', t.dt)")
        # The literal '%Y' must NOT be picked up as an identifier.
        assert refs == [("t", "dt")]

    def test_arithmetic_with_aggregations(self):
        refs = _extract_column_refs("CAST(SUM(t.x) AS REAL) / COUNT(*)")
        assert refs == [("t", "x")]

    def test_count_star_has_no_refs(self):
        assert _extract_column_refs("COUNT(*)") == []

    def test_unqualified_column(self):
        refs = _extract_column_refs("UPPER(name)")
        assert refs == [(None, "name")]

    def test_skips_keywords_and_types(self):
        refs = _extract_column_refs("CAST(x AS INTEGER)")
        # Only x is a column ref; CAST, AS, INTEGER are not.
        assert refs == [(None, "x")]

    def test_multiple_columns_in_expression(self):
        refs = _extract_column_refs("a.x + b.y")
        assert refs == [("a", "x"), ("b", "y")]

    def test_string_literal_with_dot(self):
        # An identifier inside a quoted string must not be extracted.
        refs = _extract_column_refs("REPLACE(t.col, 'a.b', 'c')")
        assert refs == [("t", "col")]


class TestFunctionExpressionValidation:
    def test_substr_on_existing_column(self, synthetic_validator):
        spec = Spec(
            select=[SelectExpr(column="SUBSTR(t.col, 1, 4)")],
            from_tables=["t"],
        )
        result = synthetic_validator.validate(spec)
        assert not any(e.category == "column" for e in result.errors), [
            e.message for e in result.errors
        ]

    def test_strftime_on_existing_date_column(self, synthetic_validator):
        spec = Spec(
            select=[SelectExpr(column="strftime('%Y', events.dt)")],
            from_tables=["events"],
        )
        result = synthetic_validator.validate(spec)
        assert not any(e.category == "column" for e in result.errors), [
            e.message for e in result.errors
        ]

    def test_cast_sum_over_count(self, synthetic_validator):
        spec = Spec(
            select=[SelectExpr(column="CAST(SUM(t.x) AS FLOAT) / COUNT(*)")],
            from_tables=["t"],
        )
        result = synthetic_validator.validate(spec)
        assert not any(e.category == "column" for e in result.errors), [
            e.message for e in result.errors
        ]

    def test_count_star_always_valid(self, synthetic_validator):
        spec = Spec(
            select=[SelectExpr(column="*", aggregation="COUNT")],
            from_tables=["t"],
        )
        result = synthetic_validator.validate(spec)
        assert not any(e.category == "column" for e in result.errors)

    def test_substr_on_missing_column_fails(self, synthetic_validator):
        spec = Spec(
            select=[SelectExpr(column="SUBSTR(t.nonexistent, 1, 4)")],
            from_tables=["t"],
        )
        result = synthetic_validator.validate(spec)
        col_errors = [e for e in result.errors if e.category == "column"]
        assert col_errors, "expected a column error for t.nonexistent"
        # Error message should cite the missing reference and ideally the expression.
        msg = col_errors[0].message
        assert "nonexistent" in msg
        assert "SUBSTR(t.nonexistent, 1, 4)" in msg

    def test_substr_in_where_clause(self, synthetic_validator):
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["t"],
            where=[FilterSpec(column="SUBSTR(t.col, 1, 4)", op="=", value="'2012'")],
        )
        result = synthetic_validator.validate(spec)
        assert not any(e.category == "column" for e in result.errors), [
            e.message for e in result.errors
        ]

    def test_substr_in_group_by(self, synthetic_validator):
        spec = Spec(
            select=[
                SelectExpr(column="SUBSTR(t.col, 1, 4)"),
                SelectExpr(column="x", aggregation="SUM"),
            ],
            from_tables=["t"],
            group_by=["SUBSTR(t.col, 1, 4)"],
        )
        result = synthetic_validator.validate(spec)
        assert not any(e.category == "column" for e in result.errors), [
            e.message for e in result.errors
        ]

    def test_string_literal_not_treated_as_column(self, synthetic_validator):
        # The quoted '2012' must not be flagged as a column reference.
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["t"],
            where=[FilterSpec(column="t.col", op="=", value="'2012'")],
        )
        result = synthetic_validator.validate(spec)
        assert not any(e.category == "column" for e in result.errors)

    def test_numeric_literal_not_treated_as_column(self, synthetic_validator):
        spec = Spec(
            select=[SelectExpr(column="t.x + 1000")],
            from_tables=["t"],
        )
        result = synthetic_validator.validate(spec)
        assert not any(e.category == "column" for e in result.errors), [
            e.message for e in result.errors
        ]


class TestSelectAliasResolution:
    def test_alias_valid_in_order_by(self, synthetic_validator):
        # SUM(t.x) AS total_x; ORDER BY total_x must be accepted as a valid identifier.
        spec = Spec(
            select=[
                SelectExpr(column="t.x", aggregation="SUM", alias="total_x"),
            ],
            from_tables=["t"],
            order_by=[OrderSpec(column="total_x", direction="DESC")],
        )
        result = synthetic_validator.validate(spec)
        assert not any(e.category == "column" for e in result.errors), [
            e.message for e in result.errors
        ]

    def test_alias_valid_in_having(self, synthetic_validator):
        spec = Spec(
            select=[
                SelectExpr(column="t.col"),
                SelectExpr(column="t.x", aggregation="SUM", alias="total_x"),
            ],
            from_tables=["t"],
            group_by=["t.col"],
            having=[FilterSpec(column="total_x", op=">", value="100")],
        )
        result = synthetic_validator.validate(spec)
        assert not any(e.category == "column" for e in result.errors), [
            e.message for e in result.errors
        ]

    def test_unknown_identifier_in_order_by_still_fails(self, synthetic_validator):
        spec = Spec(
            select=[SelectExpr(column="t.x", aggregation="SUM", alias="total_x")],
            from_tables=["t"],
            order_by=[OrderSpec(column="other_alias", direction="DESC")],
        )
        result = synthetic_validator.validate(spec)
        assert any(
            e.category == "column" and "other_alias" in e.message
            for e in result.errors
        )
