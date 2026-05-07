"""Type propagation and checking for SQL expressions.

This module validates SQL expressions against schema types:
- Aggregation result types (COUNT → INTEGER, AVG → FLOAT)
- Binary operation compatibility (can't add STRING to INTEGER)
- Function argument types

Examples:
    checker = TypeChecker(schema)
    
    # Check expression type
    checker.infer_type("singer", "COUNT(*)") → INTEGER
    checker.infer_type("orders", "SUM(amount)") → FLOAT
    
    # Validate expression
    checker.validate_expression("orders", "amount > 100")  # OK
    checker.validate_expression("orders", "amount > 'text'")  # ERROR: type mismatch
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from .schema_types import SchemaGraph, SQLType

logger = logging.getLogger("nl2sql")


# Aggregation function return types
_AGG_RETURN_TYPES: Dict[str, Optional[SQLType]] = {
    "COUNT": SQLType.INTEGER,
    "COUNT_DISTINCT": SQLType.INTEGER,
    "SUM": SQLType.FLOAT,  # Could be more precise based on input
    "AVG": SQLType.FLOAT,
    "MIN": None,  # Same as input type
    "MAX": None,  # Same as input type
    "GROUP_CONCAT": SQLType.STRING,
    "STRING_AGG": SQLType.STRING,
    "ARRAY_AGG": SQLType.UNKNOWN,
    "LISTAGG": SQLType.STRING,
}

# Comparison operators and their valid type combinations
_COMPARISON_OPS = {"=", "!=", "<>", "<", ">", "<=", ">=", "LIKE", "ILIKE", "IN", "NOT IN"}

# Arithmetic operators
_ARITHMETIC_OPS = {"+", "-", "*", "/", "%"}

# Types that can be compared with each other
_COMPARABLE_TYPES: Dict[SQLType, Set[SQLType]] = {
    SQLType.INTEGER: {SQLType.INTEGER, SQLType.FLOAT},
    SQLType.FLOAT: {SQLType.INTEGER, SQLType.FLOAT},
    SQLType.STRING: {SQLType.STRING},
    SQLType.DATE: {SQLType.DATE, SQLType.DATETIME},
    SQLType.TIME: {SQLType.TIME, SQLType.DATETIME},
    SQLType.DATETIME: {SQLType.DATE, SQLType.TIME, SQLType.DATETIME},
    SQLType.BOOLEAN: {SQLType.BOOLEAN},
}

# Types that support arithmetic
_ARITHMETIC_TYPES = {SQLType.INTEGER, SQLType.FLOAT}


@dataclass
class TypeCheckError:
    """A type error in an expression.
    
    Note: Named TypeCheckError to avoid shadowing Python's builtin TypeError.
    """
    message: str
    expression: str
    severity: str = "error"  # "error" or "warning"


@dataclass
class TypeCheckResult:
    """Result of type checking."""
    valid: bool
    inferred_type: SQLType
    errors: List[TypeCheckError] = field(default_factory=list)


class TypeChecker:
    """Type checker for SQL expressions against a schema."""
    
    def __init__(self, schema: SchemaGraph):
        self.schema = schema
    
    def get_column_type(self, table: str, column: str) -> Optional[SQLType]:
        """Get the type of a column, handling table.column syntax."""
        # Handle table.column format
        if "." in column:
            parts = column.split(".", 1)
            table = parts[0]
            column = parts[1]
        
        return self.schema.get_column_type(table, column)
    
    def infer_expression_type(
        self,
        expr: str,
        context_table: Optional[str] = None,
    ) -> SQLType:
        """Infer the type of an expression.
        
        Args:
            expr: SQL expression (column, aggregation, literal, etc.)
            context_table: Default table for unqualified column names
        
        Returns:
            Inferred SQLType
        """
        expr = expr.strip()
        
        # Check for aggregation: COUNT(*), SUM(col), etc.
        agg_match = re.match(r'(\w+)\s*\(\s*(.+?)\s*\)$', expr, re.IGNORECASE)
        if agg_match:
            func_name = agg_match.group(1).upper()
            inner = agg_match.group(2)
            
            if func_name in _AGG_RETURN_TYPES:
                return_type = _AGG_RETURN_TYPES[func_name]
                if return_type is not None:
                    return return_type
                # MIN/MAX return same type as input
                if inner != "*":
                    return self.infer_expression_type(inner, context_table)
                return SQLType.UNKNOWN
        
        # Check for DISTINCT
        if expr.upper().startswith("DISTINCT "):
            return self.infer_expression_type(expr[9:], context_table)
        
        # Check for literal: number, string, etc.
        if re.match(r'^-?\d+$', expr):
            return SQLType.INTEGER
        if re.match(r'^-?\d+\.\d+$', expr):
            return SQLType.FLOAT
        if (expr.startswith("'") and expr.endswith("'")) or \
           (expr.startswith('"') and expr.endswith('"')):
            return SQLType.STRING
        if expr.upper() in ("TRUE", "FALSE"):
            return SQLType.BOOLEAN
        if expr.upper() in ("NULL",):
            return SQLType.UNKNOWN
        
        # Check for date/time literals
        if re.match(r"^DATE\s*'", expr, re.IGNORECASE):
            return SQLType.DATE
        if re.match(r"^TIME\s*'", expr, re.IGNORECASE):
            return SQLType.TIME
        if re.match(r"^TIMESTAMP\s*'", expr, re.IGNORECASE):
            return SQLType.DATETIME
        
        # Check for column reference
        if "." in expr:
            parts = expr.split(".", 1)
            col_type = self.schema.get_column_type(parts[0], parts[1])
            if col_type:
                return col_type
        elif context_table:
            col_type = self.schema.get_column_type(context_table, expr)
            if col_type:
                return col_type
        
        # Check for * (star)
        if expr == "*":
            return SQLType.UNKNOWN
        
        # Check for arithmetic expression (e.g., "a + b", "price * 1.1")
        # Require whitespace around operators, or operator between number and identifier
        # This avoids false positives like "my-column" or "user-name"
        arith_patterns = [
            r'\s[+\-*/]\s',           # Operators with spaces: "a + b"
            r'\d\s*[*/]\s*\d',        # Number * or / number: "2 * 3"
            r'\d\s*[*/]\s*\w',        # Number * or / identifier: "1.1 * price"
            r'\w\s*[*/]\s*\d',        # Identifier * or / number: "price * 1.1"
            r'\)\s*[+\-*/]\s*[\(\w]', # After paren: "(a) + b"
            r'[\w\d]\s*[+\-*/]\s*\(', # Before paren: "a + (b)"
        ]
        for pattern in arith_patterns:
            if re.search(pattern, expr):
                return SQLType.FLOAT
        
        return SQLType.UNKNOWN
    
    def check_comparison(
        self,
        left_type: SQLType,
        right_type: SQLType,
        operator: str,
    ) -> Optional[TypeCheckError]:
        """Check if a comparison is valid.
        
        Returns TypeCheckError if invalid, None if valid.
        """
        if left_type == SQLType.UNKNOWN or right_type == SQLType.UNKNOWN:
            return None  # Can't validate unknown types
        
        # LIKE/ILIKE requires string
        if operator.upper() in ("LIKE", "ILIKE", "NOT LIKE", "NOT ILIKE"):
            if left_type != SQLType.STRING:
                return TypeCheckError(
                    message=f"LIKE requires STRING, got {left_type.name}",
                    expression=f"<{left_type.name}> {operator} <{right_type.name}>",
                )
            return None
        
        # Check compatibility
        compatible = _COMPARABLE_TYPES.get(left_type, set())
        if right_type not in compatible and left_type not in _COMPARABLE_TYPES.get(right_type, set()):
            return TypeCheckError(
                message=f"Cannot compare {left_type.name} with {right_type.name}",
                expression=f"<{left_type.name}> {operator} <{right_type.name}>",
            )
        
        return None
    
    def check_arithmetic(
        self,
        left_type: SQLType,
        right_type: SQLType,
        operator: str,
    ) -> Optional[TypeCheckError]:
        """Check if arithmetic operation is valid."""
        if left_type == SQLType.UNKNOWN or right_type == SQLType.UNKNOWN:
            return None
        
        if left_type not in _ARITHMETIC_TYPES:
            return TypeCheckError(
                message=f"Cannot use {operator} with {left_type.name}",
                expression=f"<{left_type.name}> {operator} <{right_type.name}>",
            )
        if right_type not in _ARITHMETIC_TYPES:
            return TypeCheckError(
                message=f"Cannot use {operator} with {right_type.name}",
                expression=f"<{left_type.name}> {operator} <{right_type.name}>",
            )
        
        return None
    
    def validate_filter(
        self,
        column: str,
        operator: str,
        value: str,
        context_table: Optional[str] = None,
    ) -> TypeCheckResult:
        """Validate a filter expression (column op value).
        
        Args:
            column: Column name (may include table prefix)
            operator: Comparison operator
            value: Value being compared
            context_table: Default table for unqualified columns
        
        Returns:
            TypeCheckResult with validity and any errors
        """
        errors = []
        
        # Get column type
        col_type = self.infer_expression_type(column, context_table)
        val_type = self.infer_expression_type(value, context_table)
        
        # Check comparison validity
        error = self.check_comparison(col_type, val_type, operator)
        if error:
            errors.append(error)
        
        return TypeCheckResult(
            valid=len(errors) == 0,
            inferred_type=SQLType.BOOLEAN,  # Comparisons return boolean
            errors=errors,
        )
    
    def validate_select_expr(
        self,
        expr: str,
        context_table: Optional[str] = None,
    ) -> TypeCheckResult:
        """Validate a SELECT expression.
        
        Checks that the expression is well-typed.
        """
        errors = []
        inferred = self.infer_expression_type(expr, context_table)
        
        # Check for aggregation on non-aggregatable types
        agg_match = re.match(r'(SUM|AVG)\s*\(\s*(.+?)\s*\)$', expr, re.IGNORECASE)
        if agg_match:
            func = agg_match.group(1).upper()
            inner = agg_match.group(2)
            inner_type = self.infer_expression_type(inner, context_table)
            
            if inner_type not in _ARITHMETIC_TYPES and inner_type != SQLType.UNKNOWN:
                errors.append(TypeCheckError(
                    message=f"{func} requires numeric type, got {inner_type.name}",
                    expression=expr,
                ))
        
        return TypeCheckResult(
            valid=len(errors) == 0,
            inferred_type=inferred,
            errors=errors,
        )
    
    def validate_join(
        self,
        left_table: str,
        left_col: str,
        right_table: str,
        right_col: str,
    ) -> TypeCheckResult:
        """Validate a JOIN condition (type compatibility).
        
        Checks that the join columns have compatible types.
        """
        errors = []
        
        left_type = self.schema.get_column_type(left_table, left_col)
        right_type = self.schema.get_column_type(right_table, right_col)
        
        if left_type is None:
            errors.append(TypeCheckError(
                message=f"Column {left_table}.{left_col} not found",
                expression=f"{left_table}.{left_col}",
            ))
        if right_type is None:
            errors.append(TypeCheckError(
                message=f"Column {right_table}.{right_col} not found",
                expression=f"{right_table}.{right_col}",
            ))
        
        if left_type and right_type and left_type != right_type:
            # Check if compatible (e.g., INT = INT is OK)
            if left_type != SQLType.UNKNOWN and right_type != SQLType.UNKNOWN:
                compatible = _COMPARABLE_TYPES.get(left_type, set())
                if right_type not in compatible:
                    errors.append(TypeCheckError(
                        message=f"Join type mismatch: {left_type.name} vs {right_type.name}",
                        expression=f"{left_table}.{left_col} = {right_table}.{right_col}",
                        severity="warning",  # Some DBs allow implicit conversion
                    ))
        
        return TypeCheckResult(
            valid=not any(e.severity == "error" for e in errors),
            inferred_type=SQLType.BOOLEAN,
            errors=errors,
        )
