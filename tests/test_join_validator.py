"""Tests for join_validator."""

import pytest
from nl2sql.schema_types import parse_ddl
from nl2sql.join_validator import JoinValidator, validate_joins
from nl2sql.contracts import Spec, SelectExpr, JoinSpec


@pytest.fixture
def schema():
    ddl = """
    CREATE TABLE customers (
        customer_id INT PRIMARY KEY,
        name VARCHAR(100)
    );
    
    CREATE TABLE orders (
        order_id INT PRIMARY KEY,
        customer_id INT REFERENCES customers(customer_id),
        amount DECIMAL(10,2)
    );
    
    CREATE TABLE order_items (
        item_id INT PRIMARY KEY,
        order_id INT REFERENCES orders(order_id),
        product_id INT REFERENCES products(product_id),
        quantity INT
    );
    
    CREATE TABLE products (
        product_id INT PRIMARY KEY,
        name VARCHAR(100),
        price DECIMAL(10,2)
    );
    """
    return parse_ddl(ddl)


@pytest.fixture
def validator(schema):
    return JoinValidator(schema)


class TestValidateJoinColumns:
    def test_valid_fk_join(self, validator):
        # orders.customer_id -> customers.customer_id
        result = validator.validate_join_columns(
            "orders", "customer_id",
            "customers", "customer_id"
        )
        assert result.valid
        assert len(result.errors) == 0
        assert len(result.join_path) == 1
    
    def test_valid_reverse_fk_join(self, validator):
        # customers.customer_id <- orders.customer_id (reverse)
        result = validator.validate_join_columns(
            "customers", "customer_id",
            "orders", "customer_id"
        )
        assert result.valid
    
    def test_invalid_non_fk_join(self, validator):
        # orders.order_id = customers.customer_id (not a FK)
        result = validator.validate_join_columns(
            "orders", "order_id",
            "customers", "customer_id"
        )
        # Should be warning - tables are connected but wrong columns
        assert any("does not follow a foreign key" in e.message for e in result.errors)
    
    def test_column_not_found(self, validator):
        result = validator.validate_join_columns(
            "orders", "nonexistent",
            "customers", "customer_id"
        )
        assert not result.valid
        assert any("does not exist" in e.message for e in result.errors)
    
    def test_unrelated_tables(self, validator):
        # customers and products have no direct relationship
        result = validator.validate_join_columns(
            "customers", "customer_id",
            "products", "product_id"
        )
        assert not result.valid
        # Should suggest intermediate joins
        assert any("not directly connected" in e.message or 
                   "no relationship" in e.message 
                   for e in result.errors)


class TestValidateSpecJoins:
    def test_valid_single_join(self, validator):
        spec = Spec(
            select=[SelectExpr(column="customers.name"), SelectExpr(column="orders.amount")],
            from_tables=["customers"],
            joins=[JoinSpec(
                table="orders",
                on_left="customers.customer_id",
                on_right="orders.customer_id"
            )],
        )
        result = validator.validate_spec_joins(spec)
        assert result.valid
    
    def test_missing_join_for_referenced_table(self, validator):
        spec = Spec(
            select=[
                SelectExpr(column="customers.name"),
                SelectExpr(column="products.name"),  # products not joined!
            ],
            from_tables=["customers"],
            joins=[],
        )
        result = validator.validate_spec_joins(spec)
        assert not result.valid
        assert any("products" in e.message and "not in FROM or JOIN" in e.message 
                   for e in result.errors)
    
    def test_chain_join(self, validator):
        # customers -> orders -> order_items
        spec = Spec(
            select=[
                SelectExpr(column="customers.name"),
                SelectExpr(column="order_items.quantity"),
            ],
            from_tables=["customers"],
            joins=[
                JoinSpec(table="orders", on_left="customers.customer_id", on_right="orders.customer_id"),
                JoinSpec(table="order_items", on_left="orders.order_id", on_right="order_items.order_id"),
            ],
        )
        result = validator.validate_spec_joins(spec)
        assert result.valid


class TestSuggestJoins:
    def test_suggest_direct_join(self, validator):
        # Need to reach orders from customers
        suggestions = validator.suggest_joins("customers", ["orders"])
        assert len(suggestions) == 1
        assert suggestions[0].table == "orders"
        assert "customer_id" in suggestions[0].on_left
        assert "customer_id" in suggestions[0].on_right
    
    def test_suggest_chain_join(self, validator):
        # Need to reach order_items from customers (2 hops)
        suggestions = validator.suggest_joins("customers", ["order_items"])
        assert len(suggestions) == 2
        # First: customers -> orders
        # Second: orders -> order_items


class TestValidateSpecWithSchema:
    def test_convenience_function(self, schema):
        spec = Spec(
            select=[SelectExpr(column="orders.amount")],
            from_tables=["orders"],
            joins=[],
        )
        result = validate_joins(spec, schema)
        assert result.valid
