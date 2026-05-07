"""Tests for type_checker."""

import pytest
from nl2sql.schema_types import parse_ddl, SQLType
from nl2sql.type_checker import TypeChecker


@pytest.fixture
def schema():
    ddl = """
    CREATE TABLE orders (
        order_id INT PRIMARY KEY,
        customer_id INT,
        order_date DATE NOT NULL,
        amount DECIMAL(10,2),
        status VARCHAR(20)
    );
    
    CREATE TABLE customers (
        customer_id INT PRIMARY KEY,
        name VARCHAR(100),
        email VARCHAR(100),
        age INT
    );
    """
    return parse_ddl(ddl)


@pytest.fixture
def checker(schema):
    return TypeChecker(schema)


class TestInferExpressionType:
    def test_column_type(self, checker):
        assert checker.infer_expression_type("orders.order_id") == SQLType.INTEGER
        assert checker.infer_expression_type("orders.order_date") == SQLType.DATE
        assert checker.infer_expression_type("orders.amount") == SQLType.FLOAT
        assert checker.infer_expression_type("orders.status") == SQLType.STRING
    
    def test_column_with_context(self, checker):
        assert checker.infer_expression_type("order_id", "orders") == SQLType.INTEGER
        assert checker.infer_expression_type("name", "customers") == SQLType.STRING
    
    def test_aggregation_count(self, checker):
        assert checker.infer_expression_type("COUNT(*)") == SQLType.INTEGER
        assert checker.infer_expression_type("COUNT(order_id)", "orders") == SQLType.INTEGER
    
    def test_aggregation_sum_avg(self, checker):
        assert checker.infer_expression_type("SUM(amount)", "orders") == SQLType.FLOAT
        assert checker.infer_expression_type("AVG(amount)", "orders") == SQLType.FLOAT
    
    def test_aggregation_min_max(self, checker):
        # MIN/MAX preserve input type
        assert checker.infer_expression_type("MIN(order_date)", "orders") == SQLType.DATE
        assert checker.infer_expression_type("MAX(amount)", "orders") == SQLType.FLOAT
    
    def test_literals(self, checker):
        assert checker.infer_expression_type("42") == SQLType.INTEGER
        assert checker.infer_expression_type("3.14") == SQLType.FLOAT
        assert checker.infer_expression_type("'hello'") == SQLType.STRING
        assert checker.infer_expression_type("TRUE") == SQLType.BOOLEAN
    
    def test_arithmetic_expressions(self, checker):
        # Real arithmetic should be detected
        assert checker.infer_expression_type("a + b") == SQLType.FLOAT
        assert checker.infer_expression_type("price * 1.1") == SQLType.FLOAT
        assert checker.infer_expression_type("total - discount") == SQLType.FLOAT
        assert checker.infer_expression_type("(a + b) / 2") == SQLType.FLOAT
        
        # Column names with hyphens/underscores should NOT be detected as arithmetic
        assert checker.infer_expression_type("my-column") == SQLType.UNKNOWN
        assert checker.infer_expression_type("order_id") == SQLType.UNKNOWN
        assert checker.infer_expression_type("user-name") == SQLType.UNKNOWN


class TestValidateFilter:
    def test_valid_numeric_comparison(self, checker):
        result = checker.validate_filter("amount", ">", "100", "orders")
        assert result.valid
        assert len(result.errors) == 0
    
    def test_valid_string_comparison(self, checker):
        result = checker.validate_filter("status", "=", "'pending'", "orders")
        assert result.valid
    
    def test_valid_like(self, checker):
        result = checker.validate_filter("status", "LIKE", "'%active%'", "orders")
        assert result.valid
    
    def test_invalid_like_on_int(self, checker):
        result = checker.validate_filter("order_id", "LIKE", "'%1%'", "orders")
        assert not result.valid
        assert any("LIKE requires STRING" in e.message for e in result.errors)
    
    def test_type_mismatch_string_vs_int(self, checker):
        result = checker.validate_filter("order_id", ">", "'text'", "orders")
        assert not result.valid
        assert any("Cannot compare" in e.message for e in result.errors)


class TestValidateSelectExpr:
    def test_valid_column(self, checker):
        result = checker.validate_select_expr("orders.amount")
        assert result.valid
        assert result.inferred_type == SQLType.FLOAT
    
    def test_valid_aggregation(self, checker):
        result = checker.validate_select_expr("SUM(amount)", "orders")
        assert result.valid
        assert result.inferred_type == SQLType.FLOAT
    
    def test_invalid_sum_on_string(self, checker):
        result = checker.validate_select_expr("SUM(status)", "orders")
        assert not result.valid
        assert any("SUM requires numeric" in e.message for e in result.errors)
    
    def test_invalid_avg_on_date(self, checker):
        result = checker.validate_select_expr("AVG(order_date)", "orders")
        assert not result.valid


class TestValidateJoin:
    def test_valid_join(self, checker):
        result = checker.validate_join("orders", "customer_id", "customers", "customer_id")
        assert result.valid
    
    def test_column_not_found(self, checker):
        result = checker.validate_join("orders", "nonexistent", "customers", "customer_id")
        assert not result.valid
        assert any("not found" in e.message for e in result.errors)
    
    def test_type_mismatch_warning(self, checker):
        # This would be a type mismatch (INT vs STRING)
        result = checker.validate_join("orders", "order_id", "customers", "name")
        # Should have warning about type mismatch
        assert any("mismatch" in e.message.lower() for e in result.errors)
