from __future__ import annotations

from dataclasses import replace
from typing import Callable, Iterable, List, Sequence, Tuple

from ..config import Config
from ..contracts import Candidate, Decision, ExecResult, Solution, Task
from ..orchestrator import orchestrate
from ..tools.exec import check_exec_available, fingerprint_result, run_sql
from ..tools.lint import lint_sql
from ..tools.normalize import (
    detect_compact_date_columns,
    normalize_sql,
    rewrite_compact_date_predicates,
)
from ..tools.profile import sample_text_columns
from ..tools.schema import build_schema_index, load_schema_sqlite
from ..usage import UsageTracker
from .metrics import bootstrap_ci95, execution_accuracy, execution_match_details, usage_summary

ABLATION_VARIANTS: Tuple[str, ...] = ("A0", "A1", "A2", "A3", "A4")
_DIRECT_SQL_STYLES: Tuple[str, ...] = ("direct", "cte", "explicit_joins", "verbose_aliases")


def _schema_text_for_task(task: Task) -> str | None:
    if task.meta and task.meta.get("schema_text"):
        return str(task.meta.get("schema_text"))
    if task.db_path and task.dialect.lower() == "sqlite":
        return load_schema_sqlite(task.db_path)
    return None


def _yyyymm_columns_for_task(task: Task, schema_text: str | None) -> dict[str, str]:
    """Return ``{table.col: format_label}`` for sampled compact-date columns.

    Used by the A0/A4 direct-generation paths, which don't have access to a
    grounded ``Evidence`` object. Samples are pulled directly from the SQLite
    database; non-SQLite tasks return ``{}``. The format label
    (``"YYYY"``/``"YYYYMM"``/``"YYYYMMDD"``) lets the rewriter pick the right
    SUBSTR slice for month/day extraction.
    """
    if not task.db_path or task.dialect.lower() != "sqlite" or not schema_text:
        return {}
    try:
        index = build_schema_index(schema_text)
    except Exception:
        return {}
    column_samples: dict[str, list[str]] = {}
    for table, columns in index.tables.items():
        if not columns:
            continue
        # Mirror grounding.py's column selection: skip obvious id columns,
        # cap to 3 sampled columns per table, k=5 distinct values each.
        text_cols = [
            c for c in columns
            if not c.lower().endswith("_id") and c.lower() != "id"
        ]
        if not text_cols:
            text_cols = columns[:1]
        text_cols = text_cols[:3]
        try:
            multi = sample_text_columns(
                task.db_path, table, text_cols, k=5, dialect=task.dialect,
            )
        except Exception:
            continue
        for col_name, values in multi.items():
            if values:
                column_samples[f"{table}.{col_name}"] = list(values)
    return detect_compact_date_columns(column_samples)


def _make_task_solver(
    solve_fn: Callable[[Task, Config, object | None, UsageTracker | None, str | None], Solution],
    tasks: Iterable[Task],
    cfg: Config,
    *,
    llm=None,
    llm_factory=None,
) -> Tuple[List[Solution], dict]:
    solutions: List[Solution] = []
    flags: List[bool] = []
    task_trackers: List[UsageTracker] = []

    for task in tasks:
        task_tracker = None
        task_llm = llm
        if llm_factory is not None:
            task_tracker = UsageTracker(cfg.cost_cap_usd, cfg.wall_time_cap_s)
            task_trackers.append(task_tracker)
            task_llm = llm_factory(task_tracker)

        solution = solve_fn(task, cfg, task_llm, task_tracker, _schema_text_for_task(task))
        solutions.append(solution)

        if task.gold_sql and task.db_path:
            match, _details = execution_match_details(
                task.db_path,
                solution.candidate.sql,
                task.gold_sql,
                task.dialect,
            )
            flags.append(match)

    metrics = {
        "execution_accuracy": execution_accuracy(flags),
        "execution_accuracy_ci95": bootstrap_ci95([1.0 if flag else 0.0 for flag in flags]),
    }
    metrics.update(usage_summary(task_trackers))
    return solutions, metrics


def _heuristic_candidate(task: Task) -> Candidate:
    """Return a no-SQL placeholder when the LLM/schema is unavailable.

    Previously this emitted ``SELECT * FROM {task.db_id}`` which polluted the
    candidate pool with garbage (the db_id is not even a real table for BIRD).
    We instead emit an empty-SQL candidate tagged ``no_sql`` with score 0 so
    metrics can distinguish degenerate fallbacks from real attempts.
    """
    del task  # tag-only candidate; no schema-derived hints
    return Candidate(candidate_id="c1", sql="", plan="no_sql", score=0.0)


def _direct_prompt(task: Task, schema_text: str, style: str) -> str:
    style_hint = {
        "direct": "Write the most direct correct SQL.",
        "cte": "Use a CTE only if it materially clarifies the query.",
        "explicit_joins": "Prefer explicit JOIN clauses.",
        "verbose_aliases": "Use readable aliases for intermediate expressions.",
    }[style]
    return (
        "You are SQLGen. Generate SQL for the question using only the schema below.\n"
        "Return JSON with a single key 'sql'.\n\n"
        f"Question: {task.question}\n"
        f"Dialect: {task.dialect}\n"
        f"Schema:\n{schema_text}\n\n"
        f"{style_hint}\n"
    )


def _generate_direct_candidates(task: Task, schema_text: str | None, llm, num_candidates: int) -> List[Candidate]:
    if llm is None or schema_text is None:
        return [_heuristic_candidate(task)]

    yyyymm_targets = _yyyymm_columns_for_task(task, schema_text)

    candidates: List[Candidate] = []
    import logging as _logging
    _log = _logging.getLogger("nl2sql")
    for idx in range(num_candidates):
        style = _DIRECT_SQL_STYLES[idx % len(_DIRECT_SQL_STYLES)]
        try:
            payload = llm.complete_json(_direct_prompt(task, schema_text, style))
        except Exception as exc:
            _log.warning(
                "direct candidate generation failed task=%s style=%s error=%s",
                task.task_id, style, exc.__class__.__name__,
            )
            continue
        if isinstance(payload, dict):
            raw_sql = str(payload.get("sql", ""))
        else:
            raw_sql = ""
        if yyyymm_targets and raw_sql:
            raw_sql = rewrite_compact_date_predicates(raw_sql, yyyymm_targets)
        sql = normalize_sql(raw_sql, dialect=task.dialect)
        if not sql:
            continue
        candidates.append(Candidate(candidate_id=f"c{len(candidates) + 1}", sql=sql))

    return candidates or [_heuristic_candidate(task)]


def _score_without_accord(task: Task, cfg: Config, candidates: Sequence[Candidate]) -> Candidate:
    can_execute, _reason = check_exec_available(task.dialect, task.db_path)
    executed: List[Candidate] = []

    for candidate in candidates:
        if lint_sql(candidate.sql, task.dialect):
            continue
        if can_execute and task.db_path:
            candidate.exec_result = run_sql(
                task.db_path,
                candidate.sql,
                timeout_s=cfg.exec_timeout_s,
                row_limit=cfg.sample_limit,
                dialect=task.dialect,
            )
        else:
            candidate.exec_result = ExecResult(status="error", error="execution unavailable")
        executed.append(candidate)

    if not executed:
        return candidates[0]

    clusters: dict[str, List[Candidate]] = {}
    for candidate in executed:
        if candidate.exec_result and candidate.exec_result.status == "ok":
            fp = fingerprint_result(candidate.exec_result.columns, candidate.exec_result.sample_rows)
            clusters.setdefault(fp, []).append(candidate)

    if clusters:
        largest = max(clusters.values(), key=len)
        return largest[0]

    for candidate in executed:
        if candidate.exec_result and candidate.exec_result.status == "ok":
            return candidate
    return executed[0]


def _solve_direct_single(task: Task, cfg: Config, llm, tracker: UsageTracker | None, schema_text: str | None) -> Solution:
    del tracker
    candidates = _generate_direct_candidates(task, schema_text, llm, 1)
    candidate = _score_without_accord(task, cfg, candidates)
    return Solution(
        task_id=task.task_id,
        candidate=candidate,
        decision=Decision(final_candidate_id=candidate.candidate_id, confidence=0.0, stop_reason="a0_direct"),
    )


def _solve_direct_search(task: Task, cfg: Config, llm, tracker: UsageTracker | None, schema_text: str | None) -> Solution:
    del tracker
    candidates = _generate_direct_candidates(task, schema_text, llm, cfg.max_candidates)
    candidate = _score_without_accord(task, cfg, candidates)
    return Solution(
        task_id=task.task_id,
        candidate=candidate,
        decision=Decision(final_candidate_id=candidate.candidate_id, confidence=0.0, stop_reason="a4_search"),
    )


def _solve_orchestrated(task: Task, cfg: Config, llm, tracker: UsageTracker | None, schema_text: str | None) -> Solution:
    return orchestrate(task, cfg, llm=llm, tracker=tracker, schema_text=schema_text)


def evaluate_ablation_variant(
    tasks: Iterable[Task],
    cfg: Config,
    variant: str,
    *,
    llm=None,
    llm_factory=None,
) -> Tuple[List[Solution], dict]:
    variant = variant.upper()
    if variant == "A0":
        return _make_task_solver(_solve_direct_single, tasks, cfg, llm=llm, llm_factory=llm_factory)
    if variant == "A1":
        variant_cfg = replace(cfg, max_candidates=1, max_rounds=1, max_repair_rounds=0, adaptive_sampling=False)
        return _make_task_solver(_solve_orchestrated, tasks, variant_cfg, llm=llm, llm_factory=llm_factory)
    if variant == "A2":
        variant_cfg = replace(cfg, max_repair_rounds=0)
        return _make_task_solver(_solve_orchestrated, tasks, variant_cfg, llm=llm, llm_factory=llm_factory)
    if variant == "A3":
        return _make_task_solver(_solve_orchestrated, tasks, cfg, llm=llm, llm_factory=llm_factory)
    if variant == "A4":
        variant_cfg = replace(cfg, max_repair_rounds=0)
        return _make_task_solver(_solve_direct_search, tasks, variant_cfg, llm=llm, llm_factory=llm_factory)
    raise ValueError(f"unsupported ablation variant: {variant}")


def run_ablation_suite(
    tasks: Iterable[Task],
    cfg: Config,
    *,
    llm=None,
    llm_factory=None,
) -> dict[str, dict]:
    import json as _json
    import logging as _logging
    import os as _os
    _log = _logging.getLogger("nl2sql")
    task_list = list(tasks)
    results: dict[str, dict] = {}
    checkpoint_path = _os.environ.get("NL2SQL_ABLATION_CHECKPOINT")
    for variant in ABLATION_VARIANTS:
        try:
            _solutions, metrics = evaluate_ablation_variant(
                task_list,
                cfg,
                variant,
                llm=llm,
                llm_factory=llm_factory,
            )
            results[variant] = metrics
            _log.info("ablation variant=%s execution_accuracy=%s", variant, metrics.get("execution_accuracy"))
        except Exception as exc:
            _log.error("ablation variant=%s crashed: %s", variant, exc)
            results[variant] = {"error": str(exc), "exception": exc.__class__.__name__}
        if checkpoint_path:
            try:
                with open(checkpoint_path, "w", encoding="utf-8") as handle:
                    _json.dump(results, handle, indent=2)
            except Exception as exc:
                _log.warning("ablation checkpoint write failed: %s", exc)
    return results
