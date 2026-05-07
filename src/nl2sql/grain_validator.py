"""Grain validation for Spec.

Validates that a Spec has consistent grain semantics:
1. Selected columns must be in the grain OR be aggregated
2. GROUP BY changes grain to the grouped columns
3. Joins combine grains
4. Aggregations without GROUP BY produce scalar grain

This is a deterministic checker - no LLM involved.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from .contracts import Spec, SelectExpr
from .grain import (
    Entity,
    Grain,
    GrainError,
    GrainValidationResult,
    ColumnInfo,
    analyze_column,
)
from .time_semantics import (
    infer_time_semantics,
    validate_time_filter,
)
from .entity_registry import EntityRegistry, get_global_registry

logger = logging.getLogger("nl2sql")


def _is_aggregated(expr: SelectExpr) -> bool:
    """Check if a select expression uses aggregation."""
    return expr.aggregation is not None


def validate_spec_grain(
    spec: Spec,
    input_grain: Optional[Grain] = None,
    custom_entity_map: Optional[dict] = None,
    schema_name: Optional[str] = None,
    registry: Optional[EntityRegistry] = None,
) -> GrainValidationResult:
    """Validate grain consistency of a Spec.
    
    Args:
        spec: The query specification to validate
        input_grain: The grain of input relation(s), if known
        custom_entity_map: Custom column->entity mapping for this schema
        schema_name: Schema/database name for registry lookup
        registry: Entity registry to use (defaults to global registry)
    
    Returns:
        GrainValidationResult with validity, errors, and inferred output grain
    """
    errors: List[GrainError] = []
    
    # Use registry if schema_name provided
    if registry is None:
        registry = get_global_registry()
    
    def analyze_col(column: str) -> ColumnInfo:
        if schema_name:
            return registry.analyze(schema_name, column)
        return analyze_column(column)
    
    # Step 1: Determine base grain from FROM tables
    # For now, assume each table contributes its primary entity
    base_grain = input_grain or Grain.unknown()
    
    if spec.from_tables and base_grain.is_unknown():
        # Try to infer from table names
        table_entities = set()
        for table in spec.from_tables:
            table_lower = table.lower()
            for entity in Entity:
                if entity.name.lower() == table_lower or entity.name.lower() + "s" == table_lower:
                    table_entities.add(entity)
                    break
        if table_entities:
            base_grain = Grain(frozenset(table_entities))
    
    # Step 2: Apply joins (union of grains)
    current_grain = base_grain
    for join in spec.joins:
        # Each join potentially adds entities
        join_table = join.table.lower()
        for entity in Entity:
            if entity.name.lower() == join_table or entity.name.lower() + "s" == join_table:
                current_grain = current_grain.union(Grain.of(entity))
                break
    
    # Step 3: Apply GROUP BY (changes grain to grouped columns)
    has_aggregation = any(_is_aggregated(expr) for expr in spec.select)
    
    if spec.group_by:
        # GROUP BY sets the grain to the grouped columns
        group_entities = set()
        for col in spec.group_by:
            col_info = analyze_col(col)
            # Only identity columns contribute to grain
            if col_info.is_identity and col_info.entity != Entity.UNKNOWN:
                group_entities.add(col_info.entity)
            elif col_info.entity != Entity.UNKNOWN:
                # Grouping by an attribute - this IS a grain dimension
                group_entities.add(col_info.entity)
        
        if group_entities:
            output_grain = Grain(frozenset(group_entities))
        else:
            output_grain = Grain.unknown()
            errors.append(GrainError(
                message=f"GROUP BY columns {spec.group_by} could not be mapped to entities",
                severity="warning"
            ))
    elif has_aggregation:
        # Aggregation without GROUP BY produces scalar
        output_grain = Grain.scalar()
    else:
        # No aggregation, no GROUP BY - grain unchanged
        output_grain = current_grain
    
    # Step 4: Validate SELECT expressions against output grain
    # Rule: non-aggregated columns must belong to an entity in the grain
    for expr in spec.select:
        if expr.column == "*":
            continue
        
        if _is_aggregated(expr):
            # Aggregated expressions are always OK
            continue
        
        # Non-aggregated column - analyze it
        col_info = analyze_col(expr.column)
        
        if col_info.entity == Entity.UNKNOWN:
            errors.append(GrainError(
                message=f"Column '{expr.column}' could not be mapped to an entity",
                severity="warning"
            ))
            continue
        
        if output_grain.is_scalar():
            errors.append(GrainError(
                message=f"Column '{expr.column}' selected without aggregation, but query produces scalar (no GROUP BY)",
                severity="error"
            ))
        elif not output_grain.is_unknown() and col_info.entity not in output_grain.entities:
            # The column's entity is not in the grain - this is an error
            errors.append(GrainError(
                message=f"Column '{expr.column}' belongs to {col_info.entity.name}, but grain is {output_grain}",
                severity="error"
            ))
    
    # Step 5: Check for dangerous patterns
    
    # Pattern: SELECT with aggregation but also non-aggregated columns without GROUP BY
    if has_aggregation and not spec.group_by:
        non_agg_cols = [expr.column for expr in spec.select if not _is_aggregated(expr) and expr.column != "*"]
        if non_agg_cols:
            errors.append(GrainError(
                message=f"Mixing aggregated and non-aggregated columns without GROUP BY: {non_agg_cols}",
                severity="error"
            ))
    
    # Pattern: GROUP BY with columns not in SELECT (warning, not error)
    if spec.group_by:
        select_cols = {expr.column.split(".")[-1].lower() for expr in spec.select}
        for group_col in spec.group_by:
            col_name = group_col.split(".")[-1].lower()
            if col_name not in select_cols:
                errors.append(GrainError(
                    message=f"GROUP BY column '{group_col}' not in SELECT (may be intentional)",
                    severity="warning"
                ))
    
    # Step 6: Infer and validate time semantics
    select_columns = [expr.column for expr in spec.select]
    time_sem = infer_time_semantics(
        columns=select_columns,
        group_by=spec.group_by,
        has_aggregation=has_aggregation,
    )
    
    # Check time-related filters for dangerous patterns
    for filter_spec in spec.where:
        col_lower = filter_spec.column.lower()
        if any(t in col_lower for t in ["date", "time", "year", "month", "day", "ts"]):
            time_result = validate_time_filter(time_sem, filter_spec.column, filter_spec.value)
            for te in time_result.errors:
                errors.append(GrainError(message=te.message, severity=te.severity))
    
    # Determine validity
    has_errors = any(e.severity == "error" for e in errors)
    
    result = GrainValidationResult(
        valid=not has_errors,
        errors=errors,
        inferred_grain=output_grain,
    )
    
    if errors:
        for error in errors:
            if error.severity == "error":
                logger.warning("grain validation: %s", error.message)
            else:
                logger.debug("grain validation: %s", error.message)
    
    logger.debug("time semantics: %s", time_sem)
    
    return result


def validate_grain_transition(
    from_grain: Grain,
    to_grain: Grain,
    operation: str,
) -> GrainValidationResult:
    """Validate that a grain transition is legal.
    
    Args:
        from_grain: Input grain
        to_grain: Output grain
        operation: Description of the operation (for error messages)
    
    Returns:
        GrainValidationResult
    """
    errors: List[GrainError] = []
    
    # Coarsening (aggregation) is always allowed: {customer, day} -> {customer}
    if to_grain.is_subset_of(from_grain):
        return GrainValidationResult(valid=True, inferred_grain=to_grain)
    
    # Refinement (fan-out) needs explicit justification
    if from_grain.is_subset_of(to_grain):
        # This happens with joins - allowed but flagged
        errors.append(GrainError(
            message=f"{operation}: grain refined from {from_grain} to {to_grain} (fan-out)",
            severity="warning"
        ))
        return GrainValidationResult(valid=True, errors=errors, inferred_grain=to_grain)
    
    # Incompatible grains
    errors.append(GrainError(
        message=f"{operation}: incompatible grain transition from {from_grain} to {to_grain}",
        severity="error"
    ))
    
    return GrainValidationResult(valid=False, errors=errors, inferred_grain=to_grain)
