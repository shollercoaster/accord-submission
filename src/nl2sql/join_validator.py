"""JOIN validation against schema foreign keys.

This module validates that JOINs in a query follow actual FK relationships
defined in the schema. It catches errors like:
- Joining on columns that aren't FKs
- Joining tables that have no relationship
- Missing required JOINs to access a table's columns

Examples:
    validator = JoinValidator(schema)
    
    # Valid: orders.customer_id -> customers.customer_id (FK exists)
    validator.validate_join("orders", "customer_id", "customers", "customer_id")
    
    # Invalid: orders.order_id -> customers.customer_id (not a FK)
    validator.validate_join("orders", "order_id", "customers", "customer_id")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

from .contracts import Spec, JoinSpec
from .schema_types import SchemaGraph, ForeignKey

logger = logging.getLogger("nl2sql")


@dataclass
class JoinError:
    """A join validation error."""
    message: str
    severity: str = "error"  # "error" or "warning"
    suggestion: Optional[str] = None


@dataclass
class JoinValidationResult:
    """Result of join validation."""
    valid: bool
    errors: List[JoinError] = field(default_factory=list)
    suggested_joins: List[JoinSpec] = field(default_factory=list)
    join_path: List[ForeignKey] = field(default_factory=list)


class JoinValidator:
    """Validates JOINs against schema foreign key relationships."""
    
    def __init__(self, schema: SchemaGraph):
        self.schema = schema
    
    def validate_join_columns(
        self,
        left_table: str,
        left_col: str,
        right_table: str,
        right_col: str,
    ) -> JoinValidationResult:
        """Validate a single JOIN condition against FK relationships.
        
        Checks:
        1. Both columns exist
        2. The join follows a defined FK relationship (or reverse FK)
        
        Args:
            left_table: Left table name
            left_col: Left column name
            right_table: Right table name
            right_col: Right column name
        
        Returns:
            JoinValidationResult with validity and any errors
        """
        errors = []
        
        # Check columns exist
        left_exists = self.schema.get_column(left_table, left_col) is not None
        right_exists = self.schema.get_column(right_table, right_col) is not None
        
        if not left_exists:
            errors.append(JoinError(
                message=f"Column {left_table}.{left_col} does not exist",
                severity="error",
            ))
        if not right_exists:
            errors.append(JoinError(
                message=f"Column {right_table}.{right_col} does not exist",
                severity="error",
            ))
        
        if errors:
            return JoinValidationResult(valid=False, errors=errors)
        
        # Check if this matches a FK relationship
        # FK can go either direction: left->right or right->left
        
        # Check: left.left_col -> right.right_col
        fks_from_left = self.schema.get_fks_from(left_table, left_col)
        for fk in fks_from_left:
            if fk.to_table.lower() == right_table.lower() and \
               fk.to_column.lower() == right_col.lower():
                return JoinValidationResult(valid=True, join_path=[fk])
        
        # Check: right.right_col -> left.left_col (reverse FK)
        fks_from_right = self.schema.get_fks_from(right_table, right_col)
        for fk in fks_from_right:
            if fk.to_table.lower() == left_table.lower() and \
               fk.to_column.lower() == left_col.lower():
                return JoinValidationResult(valid=True, join_path=[fk])
        
        # Check: FK pointing TO left from right
        fks_to_left = self.schema.get_fks_to(left_table, left_col)
        for fk in fks_to_left:
            if fk.from_table.lower() == right_table.lower() and \
               fk.from_column.lower() == right_col.lower():
                return JoinValidationResult(valid=True, join_path=[fk])
        
        # Check: FK pointing TO right from left
        fks_to_right = self.schema.get_fks_to(right_table, right_col)
        for fk in fks_to_right:
            if fk.from_table.lower() == left_table.lower() and \
               fk.from_column.lower() == left_col.lower():
                return JoinValidationResult(valid=True, join_path=[fk])
        
        # No FK relationship found
        # Check if tables are connected at all
        if self.schema.tables_connected(left_table, right_table):
            # Tables are connected via a declared FK, but the spec picked
            # different columns. This is the schema-linker bug we're guarding
            # against (e.g. JOIN ON cards.id = legalities.id when the schema
            # declares legalities.uuid -> cards.uuid). Reject hard: the join
            # MUST follow the declared FK columns when one exists between
            # these tables. (Paper Section 3.3, check #3.)
            errors.append(JoinError(
                message=f"Join {left_table}.{left_col} = {right_table}.{right_col} "
                       f"does not follow a foreign key relationship",
                severity="error",
                suggestion=self._suggest_correct_join(left_table, right_table),
            ))
        else:
            # Tables have no direct relationship
            path = self.schema.find_join_path(left_table, right_table)
            if path:
                errors.append(JoinError(
                    message=f"Tables {left_table} and {right_table} are not directly connected. "
                           f"Need intermediate joins via: {' -> '.join(fk.to_table for fk in path)}",
                    severity="error",
                    suggestion=self._format_join_path(path),
                ))
            else:
                errors.append(JoinError(
                    message=f"Tables {left_table} and {right_table} have no relationship in schema",
                    severity="error",
                ))
        
        return JoinValidationResult(
            valid=not any(e.severity == "error" for e in errors),
            errors=errors,
        )
    
    def _suggest_correct_join(self, table1: str, table2: str) -> Optional[str]:
        """Suggest the correct join columns based on FK."""
        for fk in self.schema.foreign_keys:
            if fk.from_table.lower() == table1.lower() and fk.to_table.lower() == table2.lower():
                return f"Use: {fk.from_table}.{fk.from_column} = {fk.to_table}.{fk.to_column}"
            if fk.from_table.lower() == table2.lower() and fk.to_table.lower() == table1.lower():
                return f"Use: {fk.to_table}.{fk.to_column} = {fk.from_table}.{fk.from_column}"
        return None
    
    def _format_join_path(self, path: List[ForeignKey]) -> str:
        """Format a join path as SQL-like suggestion."""
        if not path:
            return ""
        suggestions = []
        for fk in path:
            suggestions.append(f"JOIN {fk.to_table} ON {fk.from_table}.{fk.from_column} = {fk.to_table}.{fk.to_column}")
        return "; ".join(suggestions)
    
    def validate_spec_joins(self, spec: Spec) -> JoinValidationResult:
        """Validate all JOINs in a Spec.
        
        Also checks if all referenced tables are properly joined.
        """
        errors = []
        all_paths = []
        
        # Validate each explicit join
        for join in spec.joins:
            if not join.on_left or not join.on_right:
                errors.append(JoinError(
                    message=f"Join to {join.table} missing ON condition",
                    severity="error",
                ))
                continue
            
            # Parse left side: "table.column" or just "column"
            if "." in join.on_left:
                left_parts = join.on_left.split(".", 1)
                left_table, left_col = left_parts[0], left_parts[1]
            else:
                # Assume from first table in from_tables
                left_table = spec.from_tables[0] if spec.from_tables else ""
                left_col = join.on_left
            
            # Parse right side
            if "." in join.on_right:
                right_parts = join.on_right.split(".", 1)
                right_table, right_col = right_parts[0], right_parts[1]
            else:
                right_table = join.table
                right_col = join.on_right
            
            result = self.validate_join_columns(left_table, left_col, right_table, right_col)
            errors.extend(result.errors)
            all_paths.extend(result.join_path)
        
        # Check if all referenced tables are reachable
        referenced_tables = self._extract_referenced_tables(spec)
        joined_tables = set(spec.from_tables)
        for join in spec.joins:
            joined_tables.add(join.table.lower())
        
        for table in referenced_tables:
            if table.lower() not in {t.lower() for t in joined_tables}:
                errors.append(JoinError(
                    message=f"Table '{table}' is referenced but not in FROM or JOIN",
                    severity="error",
                ))
        
        return JoinValidationResult(
            valid=not any(e.severity == "error" for e in errors),
            errors=errors,
            join_path=all_paths,
        )
    
    def _extract_referenced_tables(self, spec: Spec) -> Set[str]:
        """Extract all table names referenced in the spec."""
        tables = set()
        
        # From SELECT expressions
        for expr in spec.select:
            if "." in expr.column:
                tables.add(expr.column.split(".")[0])
        
        # From WHERE conditions
        for filter_spec in spec.where:
            if "." in filter_spec.column:
                tables.add(filter_spec.column.split(".")[0])
        
        # From GROUP BY
        for col in spec.group_by:
            if "." in col:
                tables.add(col.split(".")[0])
        
        # From ORDER BY
        for order in spec.order_by:
            if "." in order.column:
                tables.add(order.column.split(".")[0])
        
        return tables
    
    def suggest_joins(
        self,
        from_table: str,
        needed_tables: List[str],
    ) -> List[JoinSpec]:
        """Suggest JOINs to connect from_table to all needed_tables.
        
        Uses FK relationships to build the join path.
        """
        suggested = []
        reached = {from_table.lower()}
        
        for target in needed_tables:
            if target.lower() in reached:
                continue
            
            # Find path from any reached table to target
            for source in list(reached):
                path = self._find_path_with_direction(source, target)
                if path:
                    for join_table, on_left, on_right in path:
                        if join_table.lower() not in reached:
                            suggested.append(JoinSpec(
                                table=join_table,
                                join_type="INNER",
                                on_left=on_left,
                                on_right=on_right,
                            ))
                            reached.add(join_table.lower())
                    break
        
        return suggested
    
    def _find_path_with_direction(
        self,
        from_table: str,
        to_table: str,
    ) -> Optional[List[Tuple[str, str, str]]]:
        """Find join path with correct column directions.
        
        Returns list of (table_to_join, on_left_expr, on_right_expr)
        """
        from_lower = from_table.lower()
        to_lower = to_table.lower()
        
        if from_lower == to_lower:
            return []
        
        # BFS with tracking of which side we came from
        from collections import deque
        # Queue items: (current_table, path_so_far)
        # path_so_far: list of (table_to_join, on_left, on_right)
        queue: deque[tuple[str, List[Tuple[str, str, str]]]] = deque([(from_lower, [])])
        visited = {from_lower}
        
        while queue:
            current, path = queue.popleft()
            
            if len(path) >= 3:
                continue
            
            # Check all FKs
            for fk in self.schema.foreign_keys:
                next_table = None
                join_info = None
                
                # FK goes from current to somewhere
                if fk.from_table.lower() == current:
                    next_table = fk.to_table.lower()
                    # We're at from_table, joining to to_table
                    # ON current.from_col = next.to_col
                    join_info = (
                        fk.to_table,
                        f"{fk.from_table}.{fk.from_column}",
                        f"{fk.to_table}.{fk.to_column}",
                    )
                # FK goes from somewhere to current (reverse direction)
                elif fk.to_table.lower() == current:
                    next_table = fk.from_table.lower()
                    # We're at to_table, joining to from_table
                    # ON current.to_col = next.from_col
                    join_info = (
                        fk.from_table,
                        f"{fk.to_table}.{fk.to_column}",
                        f"{fk.from_table}.{fk.from_column}",
                    )
                
                if next_table and next_table not in visited and join_info:
                    new_path = path + [join_info]
                    if next_table == to_lower:
                        return new_path
                    visited.add(next_table)
                    queue.append((next_table, new_path))
        
        return None


def validate_joins(spec: Spec, schema: SchemaGraph) -> JoinValidationResult:
    """Convenience function to validate a Spec's joins against a schema."""
    validator = JoinValidator(schema)
    return validator.validate_spec_joins(spec)
