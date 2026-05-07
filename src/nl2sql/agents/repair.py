from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

from ..contracts import Candidate, Evidence, Plan, RepairResult, Spec
from ..llm import LLMClient
from ..tools.normalize import normalize_sql

if TYPE_CHECKING:
    from ..model_registry import ModelRegistry

logger = logging.getLogger("nl2sql")


def repair_candidate(
    spec: Spec,
    plan: Plan,
    evidence: Evidence,
    candidate: Candidate,
    llm: Optional[LLMClient] = None,
    dialect: str = "sqlite",
    registry: Optional["ModelRegistry"] = None,
    question: str = "",
    error_message: str = "",
    competing_sql: str = "",
) -> RepairResult:
    """Repair a broken SQL candidate.

    Returns a :class:`RepairResult` containing the (possibly fixed)
    candidate. Intent-level cues are surfaced so the orchestrator can rebuild
    a revised accord and re-run validation before fresh generation.

    Args:
        spec: The query specification (accord).
        plan: The execution plan.
        evidence: Schema grounding evidence.
        candidate: The candidate to repair.
        llm: Optional LLM client.
        dialect: SQL dialect.
        registry: Optional model registry.
        question: Original natural language question (for context).
        error_message: Execution error message (for targeted repair).
        competing_sql: A competing candidate's SQL (for contrast/inspiration).
    """
    # Resolve provider
    complete_json = None
    if registry is not None:
        from ..model_registry import ModelRole
        provider = registry.get_with_fallback(ModelRole.REPAIR)
        complete_json = provider.complete_json
    elif llm is not None:
        complete_json = llm.complete_json

    if complete_json is None:
        return RepairResult(candidate=candidate)

    from ..dialect_guidance import get_dialect_guidance
    dialect_hint = get_dialect_guidance(dialect)

    # Build context-rich prompt
    parts = [
        "You are SQLRepair. Fix the SQL query so it executes correctly and answers the question.\n"
        "Return JSON with key 'sql' containing the fixed SQL.\n"
        "If the error stems from a fundamental intent problem (wrong tables, "
        "missing joins, incorrect aggregation) rather than a syntax issue, "
        "also include key 'intent_issue' with a short explanation.\n",
        dialect_hint,
        "",
    ]

    if question:
        parts.append(f"Question: {question}")
    parts.append(f"Intent: {spec.intent_summary}")
    parts.append(f"Tables: {', '.join(evidence.tables)}")
    parts.append(f"Columns: {', '.join(evidence.columns[:40])}")
    parts.append(f"\nBroken SQL:\n{candidate.sql}")

    if error_message:
        parts.append(f"\nExecution error:\n{error_message}")

    if competing_sql and competing_sql != candidate.sql:
        parts.append(f"\nAlternative SQL (for reference, may or may not be correct):\n{competing_sql}")

    prompt = "\n".join(parts)

    try:
        payload = complete_json(prompt)
        intent_issue = str(payload.get("intent_issue", "")).strip() or None
        sql = normalize_sql(str(payload.get("sql", "")), dialect=dialect)
        if not sql:
            return RepairResult(candidate=candidate, intent_issue=intent_issue)

        repaired = Candidate(candidate_id=candidate.candidate_id, sql=sql, plan=candidate.plan)

        if intent_issue:
            logger.info("repair: intent issue detected – %s", intent_issue)

        return RepairResult(candidate=repaired, intent_issue=intent_issue)
    except Exception:
        logger.debug("repair LLM call failed, returning original candidate")
        return RepairResult(candidate=candidate)
