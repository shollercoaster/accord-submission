"""Grain-aware repair for Spec.

When grain validation fails, this module asks the LLM to fix the Spec
based on the specific errors detected.

Example errors and fixes:
- "Column 'stadium.name' belongs to STADIUM, but grain is {singer}"
  -> Add JOIN to stadium, or remove stadium.name from SELECT
  
- "Mixing aggregated and non-aggregated columns without GROUP BY"
  -> Add GROUP BY clause or add aggregation to non-aggregated columns
"""

from __future__ import annotations

import logging
from typing import List, Optional, TYPE_CHECKING

from ..contracts import Spec
from ..grain import GrainError
from ..grain_validator import validate_spec_grain, GrainValidationResult
from ..llm import LLMClient

if TYPE_CHECKING:
    from ..model_registry import ModelRegistry

logger = logging.getLogger("nl2sql")

_REPAIR_PROMPT = """\
You are SpecRepair. The following query specification has grain/semantic errors.
Fix the specification to resolve the errors while preserving the original intent.

Original Spec:
  Intent: {intent}
  SELECT: {select}
  FROM: {from_tables}
  JOINS: {joins}
  WHERE: {where}
  GROUP BY: {group_by}
  ORDER BY: {order_by}
  LIMIT: {limit}

Validation Errors:
{errors}

Common fixes:
1. "Column X belongs to entity Y, but grain is Z" 
   -> Either add a JOIN to include Y in the grain, or remove X from SELECT
   
2. "Mixing aggregated and non-aggregated columns without GROUP BY"
   -> Add GROUP BY for the non-aggregated columns, or wrap them in aggregation

3. "Column X selected without aggregation, but query produces scalar"
   -> Add GROUP BY to preserve the column, or remove it from SELECT

Return a corrected JSON spec with the same schema:
{{
  "intent_summary": "...",
  "select": [...],
  "from_tables": [...],
  "joins": [...],
  "where": [...],
  "group_by": [...],
  "order_by": [...],
  "limit": ...,
  "assumptions": ["explain what you changed and why"]
}}

Return JSON only.
"""


def _format_select(spec: Spec) -> str:
    parts = []
    for s in spec.select:
        if s.aggregation:
            parts.append(f"{s.aggregation}({s.column})")
        else:
            parts.append(s.column)
    return ", ".join(parts) if parts else "*"


def _format_joins(spec: Spec) -> str:
    if not spec.joins:
        return "none"
    return "; ".join(f"{j.join_type} JOIN {j.table}" for j in spec.joins)


def _format_where(spec: Spec) -> str:
    if not spec.where:
        return "none"
    return " AND ".join(f"{f.column} {f.op} {f.value}" for f in spec.where)


def _format_order(spec: Spec) -> str:
    if not spec.order_by:
        return "none"
    return ", ".join(f"{o.column} {o.direction}" for o in spec.order_by)


def _format_errors(errors: List[GrainError]) -> str:
    return "\n".join(f"- [{e.severity.upper()}] {e.message}" for e in errors)


def _parse_repaired_spec(payload: dict, original: Spec) -> Spec:
    """Parse LLM response into a Spec, filling in missing fields from original."""
    from ..agents.spec import _parse_select_expr, _parse_join_spec, _parse_filter_spec, _parse_order_spec
    
    select = [_parse_select_expr(item) for item in payload.get("select", [])]
    if not select:
        select = list(original.select)
    
    joins = [_parse_join_spec(item) for item in payload.get("joins", [])]
    where = [_parse_filter_spec(item) for item in payload.get("where", [])]
    order_by = [_parse_order_spec(item) for item in payload.get("order_by", [])]
    
    from_tables = payload.get("from_tables", [])
    if not from_tables:
        from_tables = list(original.from_tables)
    
    group_by = payload.get("group_by", [])
    
    limit = payload.get("limit")
    if limit is None:
        limit = original.limit
    elif isinstance(limit, str) and limit.isdigit():
        limit = int(limit)
    
    assumptions = [str(a) for a in payload.get("assumptions", [])]
    assumptions.extend(original.assumptions)
    
    return Spec(
        select=select,
        from_tables=from_tables,
        joins=joins,
        where=where,
        group_by=group_by,
        having=list(original.having),
        order_by=order_by,
        limit=limit,
        distinct=payload.get("distinct", original.distinct),
        assumptions=assumptions,
        ambiguities=list(original.ambiguities),
        intent_summary=payload.get("intent_summary", original.intent_summary),
    )


def repair_spec_grain(
    spec: Spec,
    validation_result: GrainValidationResult,
    llm: LLMClient,
    max_attempts: int = 2,
) -> tuple[Spec, GrainValidationResult]:
    """Attempt to repair a Spec with grain validation errors.
    
    Args:
        spec: The original Spec with errors
        validation_result: The validation result with errors
        llm: LLM client for generating repairs
        max_attempts: Maximum repair attempts
    
    Returns:
        Tuple of (repaired Spec, new validation result)
    """
    if validation_result.valid:
        return spec, validation_result
    
    current_spec = spec
    current_result = validation_result
    
    for attempt in range(max_attempts):
        # Only try to fix errors, not warnings
        errors_to_fix = [e for e in current_result.errors if e.severity == "error"]
        if not errors_to_fix:
            break
        
        logger.info("grain repair attempt %d/%d, fixing %d errors", 
                   attempt + 1, max_attempts, len(errors_to_fix))
        
        prompt = _REPAIR_PROMPT.format(
            intent=current_spec.intent_summary,
            select=_format_select(current_spec),
            from_tables=", ".join(current_spec.from_tables),
            joins=_format_joins(current_spec),
            where=_format_where(current_spec),
            group_by=", ".join(current_spec.group_by) if current_spec.group_by else "none",
            order_by=_format_order(current_spec),
            limit=current_spec.limit,
            errors=_format_errors(errors_to_fix),
        )
        
        try:
            payload = llm.complete_json(prompt)
            repaired_spec = _parse_repaired_spec(payload, current_spec)
            
            # Validate the repaired spec
            new_result = validate_spec_grain(repaired_spec)
            
            if new_result.valid:
                logger.info("grain repair succeeded after %d attempts", attempt + 1)
                return repaired_spec, new_result
            
            # Check if we made progress (fewer errors)
            old_error_count = len([e for e in current_result.errors if e.severity == "error"])
            new_error_count = len([e for e in new_result.errors if e.severity == "error"])
            
            if new_error_count < old_error_count:
                logger.debug("grain repair reduced errors from %d to %d", 
                           old_error_count, new_error_count)
                current_spec = repaired_spec
                current_result = new_result
            else:
                logger.debug("grain repair did not improve, keeping original")
                break
                
        except Exception as exc:
            logger.warning("grain repair failed: %s", exc)
            break
    
    return current_spec, current_result


def auto_repair_spec(
    spec: Spec,
    llm: Optional[LLMClient] = None,
    max_attempts: int = 2,
    registry: Optional["ModelRegistry"] = None,
) -> tuple[Spec, GrainValidationResult]:
    """Validate a Spec and automatically repair if needed.
    
    Args:
        spec: The Spec to validate and potentially repair
        llm: LLM client (if None and no registry, returns original with validation result)
        max_attempts: Maximum repair attempts
        registry: Model registry (if provided, uses REASONER role)
    
    Returns:
        Tuple of (final Spec, final validation result)
    """
    result = validate_spec_grain(spec)
    
    # Resolve LLM from registry if needed
    effective_llm = llm
    if registry is not None and llm is None:
        from ..model_registry import ModelRole
        provider = registry.get_with_fallback(ModelRole.REASONER)
        # Create a minimal LLM-like interface
        effective_llm = type("_LLM", (), {"complete_json": provider.complete_json})()
    
    if result.valid or effective_llm is None:
        return spec, result
    
    return repair_spec_grain(spec, result, effective_llm, max_attempts)
