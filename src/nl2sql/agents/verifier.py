from __future__ import annotations

import re
from typing import Optional, TYPE_CHECKING

from ..contracts import Candidate, ExecResult, Spec, VerifierReport
from ..llm import LLMClient

if TYPE_CHECKING:
    from ..model_registry import ModelRegistry


def _contains_keyword(sql: str, keyword: str) -> bool:
    return keyword.lower() in sql.lower()


def _contains_token(sql: str, token: str) -> bool:
    return re.search(rf"\b{re.escape(token)}\b", sql, re.IGNORECASE) is not None


def _is_exec_skipped(exec_result: ExecResult) -> bool:
    if exec_result.error is None:
        return False
    return exec_result.error.lower().startswith("execution skipped:")


def _normalize_column(name: str) -> str:
    return name.split(".", 1)[-1].strip().lower()


def _expected_output_names(spec: Spec) -> list[str]:
    names = []
    for expr in spec.select:
        if not expr.column:
            continue
        if expr.column == "*":
            return []
        # Use alias if present, otherwise extract column name
        if expr.alias:
            names.append(expr.alias.lower())
        else:
            # Extract just the column name from table.column format
            col_name = expr.column.split(".")[-1].lower()
            names.append(col_name)
    return names


def _rule_based_report(spec: Spec, candidate: Candidate, exec_result: ExecResult, question: str = "") -> VerifierReport:
    score = 0.0
    issues: list[str] = []
    if exec_result.status == "ok":
        score += 0.5
    elif not _is_exec_skipped(exec_result):
        issues.append(exec_result.error or "execution failed")
    if spec.limit is not None and not _contains_keyword(candidate.sql, "limit"):
        issues.append("missing limit")
    if spec.offset is not None and spec.offset > 0:
        offset_match = re.search(r"\boffset\s+(\d+)\b", candidate.sql, re.IGNORECASE)
        if offset_match is None:
            issues.append("missing offset")
        elif int(offset_match.group(1)) != spec.offset:
            issues.append("wrong offset")
    if spec.order_by and not _contains_keyword(candidate.sql, "order by"):
        issues.append("missing order by")
    if spec.group_by and not _contains_keyword(candidate.sql, "group by"):
        issues.append("missing group by")
    if spec.joins and not _contains_token(candidate.sql, "join"):
        issues.append("missing join")
    # Check required tables from from_tables
    for table in spec.from_tables:
        if table and not _contains_token(candidate.sql, table):
            issues.append(f"missing required table: {table}")
    # Check aggregations
    for expr in spec.select:
        if expr.aggregation and not _contains_keyword(candidate.sql, expr.aggregation):
            issues.append(f"missing aggregation: {expr.aggregation}")
    expected_outputs = _expected_output_names(spec)
    if expected_outputs and exec_result.columns:
        actual_outputs = [_normalize_column(name) for name in exec_result.columns if name]
        missing = [name for name in expected_outputs if name not in actual_outputs]
        extras = [name for name in actual_outputs if name not in expected_outputs]
        if missing:
            issues.append(f"missing output columns: {', '.join(missing)}")
        if extras:
            issues.append(f"extra output columns: {', '.join(extras)}")
    if not issues:
        score += 0.5
    return VerifierReport(alignment_score=min(score, 1.0), issues=issues)


def verify_candidate(
    spec: Spec,
    candidate: Candidate,
    exec_result: ExecResult,
    llm: Optional[LLMClient] = None,
    registry: Optional["ModelRegistry"] = None,
    question: str = "",
    dialect: str = "",
) -> VerifierReport:
    rule_report = _rule_based_report(spec, candidate, exec_result, question=question)

    # Resolve provider
    complete_json = None
    if registry is not None:
        from ..model_registry import ModelRole
        provider = registry.get_with_fallback(ModelRole.VERIFIER)
        complete_json = provider.complete_json
    elif llm is not None:
        complete_json = llm.complete_json

    if complete_json is not None:
        from ..dialect_guidance import get_dialect_guidance
        dialect_hint = get_dialect_guidance(dialect) if dialect else ""
        question_hint = f"Question: {question}\n" if question else ""
        prompt = (
            "You are Verifier. Check whether the SQL correctly answers the question.\n"
            "Return JSON with keys alignment_score (0.0-1.0) and issues (list of strings).\n\n"
            f"{question_hint}"
            f"Spec: {spec}\n"
            f"SQL: {candidate.sql}\n"
            f"Exec status: {exec_result.status}\n"
            f"Sample columns: {exec_result.columns}\n"
            f"Sample rows: {exec_result.sample_rows[:5]}\n"
        )
        if dialect_hint:
            prompt += f"\n{dialect_hint}\n"
        try:
            payload = complete_json(prompt)
            alignment = float(payload.get("alignment_score", 0.0))
            issues = [str(issue) for issue in payload.get("issues", [])]
            if rule_report.issues:
                alignment = min(alignment, 0.5)
                issues.extend(rule_report.issues)
            return VerifierReport(
                alignment_score=min(alignment, 1.0),
                issues=issues,
            )
        except Exception:
            pass
    return rule_report
