from __future__ import annotations

import math
import os
import random
import re
import time
import warnings
from collections import Counter
from typing import Iterable, List, Sequence, Tuple, TYPE_CHECKING

from ..tools.exec import check_exec_available, run_sql

if TYPE_CHECKING:
    from ..contracts import Solution
    from ..usage import UsageTracker


def execution_accuracy(flags: Iterable[bool]) -> float:
    total = 0
    correct = 0
    for flag in flags:
        total += 1
        if flag:
            correct += 1
    return correct / total if total else 0.0


def success_rate(flags: Iterable[bool]) -> float:
    return execution_accuracy(flags)


def bootstrap_ci95(values: Sequence[float], *, resamples: int = 1000, seed: int = 0) -> List[float]:
    if not values:
        return [0.0, 0.0]
    if len(values) == 1:
        return [values[0], values[0]]

    rng = random.Random(seed)
    means: List[float] = []
    n = len(values)
    for _ in range(resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)

    means.sort()
    lower_idx = max(0, int(0.025 * (resamples - 1)))
    upper_idx = min(resamples - 1, int(0.975 * (resamples - 1)))
    return [means[lower_idx], means[upper_idx]]


def usage_summary(trackers: Sequence["UsageTracker"]) -> dict:
    if not trackers:
        return {
            "avg_input_tokens": 0.0,
            "avg_output_tokens": 0.0,
            "avg_total_tokens": 0.0,
            "avg_cost_usd": 0.0,
            "avg_calls_per_question": 0.0,
        }

    count = float(len(trackers))
    total_input = sum(tracker.input_tokens for tracker in trackers)
    total_output = sum(tracker.output_tokens for tracker in trackers)
    total_cost = sum(tracker.total_cost_usd for tracker in trackers)
    total_calls = sum(tracker.call_count for tracker in trackers)
    return {
        "avg_input_tokens": total_input / count,
        "avg_output_tokens": total_output / count,
        "avg_total_tokens": (total_input + total_output) / count,
        "avg_cost_usd": total_cost / count,
        "avg_calls_per_question": total_calls / count,
    }


_CLAUSE_ORDER = ("SELECT", "FROM", "WHERE", "GROUP BY", "HAVING", "ORDER BY", "LIMIT")


def _extract_sql_clauses(sql: str) -> dict[str, str]:
    normalized = re.sub(r"\s+", " ", sql.strip())
    if not normalized:
        return {}

    matches = []
    for clause in _CLAUSE_ORDER:
        match = re.search(rf"\b{re.escape(clause)}\b", normalized, flags=re.IGNORECASE)
        if match:
            matches.append((match.start(), match.end(), clause.lower()))
    matches.sort()

    clause_map: dict[str, str] = {}
    for idx, (_start, end, name) in enumerate(matches):
        next_start = matches[idx + 1][0] if idx + 1 < len(matches) else len(normalized)
        clause_map[name] = normalized[end:next_start].strip().lower()
    return clause_map


def clause_fidelity(predicted_sql: str, gold_sql: str) -> float:
    gold_clauses = _extract_sql_clauses(gold_sql)
    if not gold_clauses:
        return 1.0
    predicted_clauses = _extract_sql_clauses(predicted_sql)
    matches = sum(
        1 for clause_name, clause_body in gold_clauses.items()
        if predicted_clauses.get(clause_name) == clause_body
    )
    return matches / len(gold_clauses)


def repair_preservation_rate(solutions: Sequence["Solution"]) -> float:
    """Fraction of *engaged* repair events that preserved the original accord.

    Numerator: count of `repair_preserved_accord` log entries.
    Denominator: count of `repair_preserved_accord` + `repair_revised_accord`
    entries (i.e. only tasks where repair actually fired).

    Returns 0.0 when repair never engaged across the run; pair this with
    :func:`repair_engagement_rate` to distinguish "no engagement" from
    "engaged but never preserved".
    """
    preserved = 0
    revised = 0
    for solution in solutions:
        preserved += sum(1 for item in solution.interaction_log if item == "repair_preserved_accord")
        revised += sum(1 for item in solution.interaction_log if item == "repair_revised_accord")
    total = preserved + revised
    return preserved / total if total else 0.0


def repair_engagement_rate(solutions: Sequence["Solution"]) -> float:
    """Fraction of tasks where the repair branch fired at least once.

    A task counts as "engaged" if its interaction_log contains either
    `repair_preserved_accord` or `repair_revised_accord`. This is a proxy for
    how often the orchestrator's top candidate failed execution and the
    repair loop actually ran -- distinct from whether repair *preserved* the
    accord (see :func:`repair_preservation_rate`).
    """
    if not solutions:
        return 0.0
    engaged = 0
    for solution in solutions:
        if any(
            item in ("repair_preserved_accord", "repair_revised_accord")
            for item in solution.interaction_log
        ):
            engaged += 1
    return engaged / len(solutions)


def repair_summary(solutions: Sequence["Solution"]) -> dict:
    """Combined repair metrics: triggers, engagement, preservation, counts.

    Returns a dict with:
      - repair_engagement_rate: fraction of tasks where repair fired
      - repair_engaged_count: absolute number of engaged tasks
      - repair_preserved_count: number of preserved-accord events
      - repair_revised_count: number of revised-accord events
      - repair_preservation_rate: preserved / (preserved + revised), or 0.0
        when no engagement (treat as N/A in that case).
      - repair_triggered_exec_fail_count: tasks where repair fired because
        the chosen candidate failed to execute.
      - repair_triggered_low_alignment_count: tasks where repair fired
        because the chosen candidate executed but the verifier flagged it
        as likely wrong (low alignment / minority cluster / structural
        issue).
      - repair_reverted_no_improvement_count: tasks where repair ran but
        the safety net reverted to the original candidate because the
        repaired SQL did not strictly improve alignment, exec_ok, or
        cluster size.

    Engagement is defined by repair OUTCOME markers (preserved/revised);
    trigger counts are independent and reflect that the repair branch
    actually ran, even when no improvement was accepted.
    """
    engaged = 0
    preserved = 0
    revised = 0
    triggered_exec_fail = 0
    triggered_low_alignment = 0
    reverted_no_improvement = 0
    for solution in solutions:
        log = solution.interaction_log
        task_preserved = sum(1 for item in log if item == "repair_preserved_accord")
        task_revised = sum(1 for item in log if item == "repair_revised_accord")
        preserved += task_preserved
        revised += task_revised
        if task_preserved or task_revised:
            engaged += 1
        if any(item == "repair_triggered_exec_fail" for item in log):
            triggered_exec_fail += 1
        if any(item == "repair_triggered_low_alignment" for item in log):
            triggered_low_alignment += 1
        if any(item == "repair_reverted_no_improvement" for item in log):
            reverted_no_improvement += 1
    total = preserved + revised
    n = len(solutions)
    return {
        "repair_engagement_rate": (engaged / n) if n else 0.0,
        "repair_engaged_count": engaged,
        "repair_preserved_count": preserved,
        "repair_revised_count": revised,
        "repair_preservation_rate": (preserved / total) if total else 0.0,
        "repair_triggered_exec_fail_count": triggered_exec_fail,
        "repair_triggered_low_alignment_count": triggered_low_alignment,
        "repair_reverted_no_improvement_count": reverted_no_improvement,
    }


def _row_multiset(rows: Sequence[Sequence[str]], sort_columns: bool = False) -> Counter:
    if sort_columns:
        return Counter(tuple(sorted(row)) for row in rows)
    return Counter(tuple(row) for row in rows)


def _summarize_rows(rows: Counter, limit: int) -> List[dict]:
    summary: List[dict] = []
    for row, count in rows.most_common(limit):
        summary.append({"row": list(row), "count": count})
    return summary


def execution_match_details(
    db_path: str,
    predicted_sql: str,
    ground_truth_sql: str,
    dialect: str,
    max_examples: int = 5,
) -> Tuple[bool, dict | None]:
    can_execute, reason = check_exec_available(dialect, db_path)
    if not can_execute:
        warnings.warn(f"execution match skipped: {reason}", RuntimeWarning)
        return False, {"skipped": reason}
    base_timeout = 30
    extended_timeout = int(os.getenv("NL2SQL_EXEC_TIMEOUT_EXTENDED", "90"))
    pred = run_sql(db_path, predicted_sql, timeout_s=base_timeout, dialect=dialect)
    gold = run_sql(db_path, ground_truth_sql, timeout_s=base_timeout, dialect=dialect)
    if pred.status != "ok" or gold.status != "ok":
        rerun_timeout = max(base_timeout, extended_timeout)
        rerun_pred = pred
        rerun_gold = gold
        if rerun_timeout > base_timeout:
            if pred.status != "ok" and (pred.error or "") == "interrupted":
                rerun_pred = run_sql(db_path, predicted_sql, timeout_s=rerun_timeout, dialect=dialect)
            if gold.status != "ok" and (gold.error or "") == "interrupted":
                rerun_gold = run_sql(db_path, ground_truth_sql, timeout_s=rerun_timeout, dialect=dialect)
        pred = rerun_pred
        gold = rerun_gold
        if pred.status != "ok" or gold.status != "ok":
            return False, {
                "pred_status": pred.status,
                "pred_error": pred.error,
                "gold_status": gold.status,
                "gold_error": gold.error,
            }
    pred_rows = _row_multiset(pred.sample_rows)
    gold_rows = _row_multiset(gold.sample_rows)
    if pred_rows == gold_rows:
        return True, None
    
    # Try column-order-insensitive comparison (handles SELECT a, b vs SELECT b, a)
    pred_rows_sorted = _row_multiset(pred.sample_rows, sort_columns=True)
    gold_rows_sorted = _row_multiset(gold.sample_rows, sort_columns=True)
    if pred_rows_sorted == gold_rows_sorted:
        return True, {"note": "matched with column reordering"}
    
    extra = pred_rows - gold_rows
    missing = gold_rows - pred_rows
    details = {
        "pred_rows": sum(pred_rows.values()),
        "gold_rows": sum(gold_rows.values()),
        "extra_rows": _summarize_rows(extra, max_examples),
        "missing_rows": _summarize_rows(missing, max_examples),
        "pred_sample_rows": pred.sample_rows[:max_examples],
        "gold_sample_rows": gold.sample_rows[:max_examples],
    }
    return False, details


def execution_match(db_path: str, predicted_sql: str, ground_truth_sql: str, dialect: str) -> bool:
    match, _details = execution_match_details(db_path, predicted_sql, ground_truth_sql, dialect)
    return match


def _calculate_row_match(predicted_row: Sequence[str], ground_truth_row: Sequence[str]) -> tuple[float, float, float]:
    total_columns = len(ground_truth_row)
    matches = 0
    element_in_pred_only = 0
    element_in_truth_only = 0
    for pred_val in predicted_row:
        if pred_val in ground_truth_row:
            matches += 1
        else:
            element_in_pred_only += 1
    for truth_val in ground_truth_row:
        if truth_val not in predicted_row:
            element_in_truth_only += 1
    match_percentage = matches / total_columns if total_columns else 0.0
    pred_only_percentage = element_in_pred_only / total_columns if total_columns else 0.0
    truth_only_percentage = element_in_truth_only / total_columns if total_columns else 0.0
    return match_percentage, pred_only_percentage, truth_only_percentage


def soft_f1(predicted: Sequence[Sequence[str]], ground_truth: Sequence[Sequence[str]]) -> float:
    if not predicted and not ground_truth:
        return 1.0
    predicted_list = [tuple(row) for row in predicted]
    ground_truth_list = [tuple(row) for row in ground_truth]
    used_truth = [False] * len(ground_truth_list)
    match_scores: List[float] = []
    pred_only_scores: List[float] = []
    truth_only_scores: List[float] = []
    for pred_row in predicted_list:
        best_idx = None
        best_scores = (0.0, 1.0, 0.0)
        for idx, gt_row in enumerate(ground_truth_list):
            if used_truth[idx]:
                continue
            scores = _calculate_row_match(pred_row, gt_row)
            if scores[0] > best_scores[0]:
                best_scores = scores
                best_idx = idx
        if best_idx is None:
            pred_only_scores.append(1.0)
            continue
        used_truth[best_idx] = True
        match_scores.append(best_scores[0])
        pred_only_scores.append(best_scores[1])
        truth_only_scores.append(best_scores[2])
    for idx, used in enumerate(used_truth):
        if not used:
            truth_only_scores.append(1.0)
            match_scores.append(0.0)
            pred_only_scores.append(0.0)
    tp = sum(match_scores)
    fp = sum(pred_only_scores)
    fn = sum(truth_only_scores)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def _clean_abnormal(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    std = math.sqrt(variance)
    return [x for x in values if mean - 3 * std < x < mean + 3 * std]


def r_ves(
    db_path: str,
    predicted_sql: str,
    ground_truth_sql: str,
    iterate_num: int = 20,
    dialect: str = "sqlite",
) -> float:
    can_execute, reason = check_exec_available(dialect, db_path)
    if not can_execute:
        warnings.warn(f"r_ves skipped: {reason}", RuntimeWarning)
        return 0.0
    pred = run_sql(db_path, predicted_sql, timeout_s=30, dialect=dialect)
    gold = run_sql(db_path, ground_truth_sql, timeout_s=30, dialect=dialect)
    if pred.status != "ok" or gold.status != "ok":
        return 0.0
    pred_rows = _row_multiset(pred.sample_rows)
    gold_rows = _row_multiset(gold.sample_rows)
    pred_rows_sorted = _row_multiset(pred.sample_rows, sort_columns=True)
    gold_rows_sorted = _row_multiset(gold.sample_rows, sort_columns=True)
    if pred_rows != gold_rows and pred_rows_sorted != gold_rows_sorted:
        return 0.0
    ratios: List[float] = []
    for _ in range(iterate_num):
        start = time.perf_counter()
        run_sql(db_path, predicted_sql, timeout_s=30, dialect=dialect)
        pred_time = time.perf_counter() - start
        start = time.perf_counter()
        run_sql(db_path, ground_truth_sql, timeout_s=30, dialect=dialect)
        gold_time = time.perf_counter() - start
        if pred_time > 0:
            ratios.append(gold_time / pred_time)
    processed = _clean_abnormal(ratios)
    if not processed:
        return 0.0
    time_ratio = sum(processed) / len(processed)
    if time_ratio >= 2:
        reward = 1.25
    elif time_ratio >= 1:
        reward = 1.0
    elif time_ratio >= 0.5:
        reward = 0.75
    elif time_ratio >= 0.25:
        reward = 0.5
    else:
        reward = 0.25
    return math.sqrt(reward) * 100
