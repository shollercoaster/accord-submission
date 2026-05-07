from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from ..config import Config
from ..contracts import Candidate, Decision, ExecResult, Solution, Task
from ..tools.exec import check_exec_available, fingerprint_result, run_sql
from ..tools.lint import lint_sql
from ..tools.normalize import normalize_sql
from ..tools.schema import load_schema_sqlite
from ..usage import UsageTracker
from ..example_bank import build_example_bank, format_examples_for_prompt, retrieve_examples
from .metrics import bootstrap_ci95, execution_accuracy, execution_match_details, usage_summary

BASELINE_VARIANTS: Tuple[str, ...] = ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9")
_DIRECT_SQL_STYLES: Tuple[str, ...] = ("direct", "cte", "explicit_joins", "verbose_aliases")


def _schema_text_for_task(task: Task) -> str | None:
    if task.meta and task.meta.get("schema_text"):
        return str(task.meta.get("schema_text"))
    if task.db_path and task.dialect.lower() == "sqlite":
        return load_schema_sqlite(task.db_path)
    return None


def _few_shot_text(task: Task) -> str:
    examples_path = Path(__file__).parent.parent.parent / "data" / "examples" / "seed_examples.json"
    if not examples_path.exists():
        return ""
    bank = build_example_bank(examples_path)
    examples = retrieve_examples(bank, task.question, linked_tables=(task.meta or {}).get("linked_tables") or (), k=3)
    return format_examples_for_prompt(examples)


def _direct_prompt(task: Task, schema_text: str, style: str, extra: str = "") -> str:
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
        f"{extra}"
        f"{style_hint}\n"
    )


def _heuristic_candidate(task: Task) -> Candidate:
    """Return a no-SQL placeholder when the LLM/schema is unavailable.

    Previously this emitted ``SELECT * FROM {task.db_id}`` (the db_id is not
    even a real table on BIRD), which polluted metrics with phantom matches.
    We now emit an empty-SQL candidate tagged ``no_sql`` with score 0.
    """
    del task
    return Candidate(candidate_id="c1", sql="", plan="no_sql", score=0.0)


def _request_sql(llm, prompt: str, *, candidate_id: str) -> Candidate | None:
    if llm is None:
        return None
    payload = llm.complete_json(prompt)
    sql = normalize_sql(str(payload.get("sql", "")), dialect="sqlite") if isinstance(payload, dict) else ""
    if not sql:
        return None
    return Candidate(candidate_id=candidate_id, sql=sql)


def _generate_candidates(task: Task, schema_text: str | None, llm, count: int, *, extra: str = "", style_cycle: Sequence[str] = _DIRECT_SQL_STYLES) -> List[Candidate]:
    if llm is None or schema_text is None:
        return [_heuristic_candidate(task)]
    candidates: List[Candidate] = []
    for idx in range(count):
        style = style_cycle[idx % len(style_cycle)]
        candidate = _request_sql(llm, _direct_prompt(task, schema_text, style, extra=extra), candidate_id=f"c{len(candidates) + 1}")
        if candidate is not None:
            candidates.append(candidate)
    return candidates or [_heuristic_candidate(task)]


def _score_without_accord(task: Task, cfg: Config, candidates: Sequence[Candidate], *, vote_mode: str = "execution") -> Candidate:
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

    if vote_mode == "sql":
        sql_clusters: dict[str, List[Candidate]] = {}
        for candidate in executed:
            key = normalize_sql(candidate.sql, dialect=task.dialect)
            sql_clusters.setdefault(key, []).append(candidate)
        largest = max(sql_clusters.values(), key=len)
        return largest[0]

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


def _repair_once(task: Task, cfg: Config, llm, candidate: Candidate, schema_text: str | None, *, extra: str = "") -> Candidate:
    if llm is None or schema_text is None:
        return candidate
    error = candidate.exec_result.error if candidate.exec_result else ""
    prompt = (
        "You are repairing a text-to-SQL query. Return JSON with key 'sql'.\n\n"
        f"Question: {task.question}\n"
        f"Dialect: {task.dialect}\n"
        f"Schema:\n{schema_text}\n\n"
        f"Broken SQL:\n{candidate.sql}\n\n"
        f"Execution error:\n{error}\n\n"
        f"{extra}"
        "Produce a corrected SQL query that preserves the user's intent.\n"
    )
    repaired = _request_sql(llm, prompt, candidate_id=candidate.candidate_id)
    if repaired is None:
        return candidate
    repaired.exec_result = run_sql(
        task.db_path,
        repaired.sql,
        timeout_s=cfg.exec_timeout_s,
        row_limit=cfg.sample_limit,
        dialect=task.dialect,
    ) if task.db_path else ExecResult(status="error", error="execution unavailable")
    return repaired


def _make_task_solver(solve_fn, tasks: Iterable[Task], cfg: Config, *, llm=None, llm_factory=None) -> Tuple[List[Solution], dict]:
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
            match, _details = execution_match_details(task.db_path, solution.candidate.sql, task.gold_sql, task.dialect)
            flags.append(match)

    metrics = {
        "execution_accuracy": execution_accuracy(flags),
        "execution_accuracy_ci95": bootstrap_ci95([1.0 if flag else 0.0 for flag in flags]),
    }
    metrics.update(usage_summary(task_trackers))
    return solutions, metrics


def _single_solution(task: Task, candidate: Candidate, stop_reason: str) -> Solution:
    return Solution(
        task_id=task.task_id,
        candidate=candidate,
        decision=Decision(final_candidate_id=candidate.candidate_id, confidence=0.0, stop_reason=stop_reason),
    )


def _solve_b0(task: Task, cfg: Config, llm, tracker, schema_text: str | None) -> Solution:
    del tracker
    candidate = _score_without_accord(task, cfg, _generate_candidates(task, schema_text, llm, 1), vote_mode="execution")
    return _single_solution(task, candidate, "b0_direct")


def _solve_b1(task: Task, cfg: Config, llm, tracker, schema_text: str | None) -> Solution:
    del tracker
    extra = _few_shot_text(task)
    candidate = _score_without_accord(task, cfg, _generate_candidates(task, schema_text, llm, 1, extra=extra), vote_mode="execution")
    return _single_solution(task, candidate, "b1_few_shot")


def _solve_b2(task: Task, cfg: Config, llm, tracker, schema_text: str | None) -> Solution:
    del tracker
    extra = "Reason step by step about tables, joins, grouping, and filters before emitting SQL.\n"
    candidate = _score_without_accord(task, cfg, _generate_candidates(task, schema_text, llm, 1, extra=extra), vote_mode="execution")
    return _single_solution(task, candidate, "b2_chain_of_thought")


def _solve_b3(task: Task, cfg: Config, llm, tracker, schema_text: str | None) -> Solution:
    del tracker
    extra = "Reason independently for each sample and emit SQL only.\n"
    candidate = _score_without_accord(task, cfg, _generate_candidates(task, schema_text, llm, cfg.max_candidates, extra=extra), vote_mode="sql")
    return _single_solution(task, candidate, "b3_self_consistency")


def _solve_b4(task: Task, cfg: Config, llm, tracker, schema_text: str | None) -> Solution:
    del tracker
    extra = "First derive a clause-level skeleton (SELECT, FROM, JOIN, WHERE, GROUP BY, ORDER BY, LIMIT), then emit SQL.\n"
    candidate = _score_without_accord(task, cfg, _generate_candidates(task, schema_text, llm, 1, extra=extra), vote_mode="execution")
    return _single_solution(task, candidate, "b4_din_sql_style")


def _solve_b5(task: Task, cfg: Config, llm, tracker, schema_text: str | None) -> Solution:
    del tracker
    extra = _few_shot_text(task) + "Use the retrieved examples as structural guidance, not schema copying.\n"
    candidate = _score_without_accord(task, cfg, _generate_candidates(task, schema_text, llm, 1, extra=extra), vote_mode="execution")
    return _single_solution(task, candidate, "b5_dail_sql_style")


def _solve_b6(task: Task, cfg: Config, llm, tracker, schema_text: str | None) -> Solution:
    del tracker
    extra = "Draft SQL, then self-critique for schema and join errors before returning the final SQL.\n"
    draft = _score_without_accord(task, cfg, _generate_candidates(task, schema_text, llm, 1, extra=extra), vote_mode="execution")
    repaired = _repair_once(task, cfg, llm, draft, schema_text, extra="Focus on agent-style self-critique over table choice and aggregation.\n")
    final = _score_without_accord(task, cfg, [draft, repaired], vote_mode="execution")
    return _single_solution(task, final, "b6_mac_sql_style")


def _solve_b7(task: Task, cfg: Config, llm, tracker, schema_text: str | None) -> Solution:
    del tracker
    extra = "Generate diverse candidate SQL queries that may use different join orders or decompositions.\n"
    candidate = _score_without_accord(task, cfg, _generate_candidates(task, schema_text, llm, cfg.max_candidates, extra=extra), vote_mode="execution")
    return _single_solution(task, candidate, "b7_chess_style")


def _solve_b8(task: Task, cfg: Config, llm, tracker, schema_text: str | None) -> Solution:
    del tracker
    candidates = _generate_candidates(task, schema_text, llm, cfg.max_candidates, extra="Generate a draft SQL candidate pool.\n")
    best = _score_without_accord(task, cfg, candidates, vote_mode="execution")
    if best.exec_result and best.exec_result.status != "ok":
        repaired = _repair_once(task, cfg, llm, best, schema_text, extra="Repair the SQL using the execution error as the main signal.\n")
        best = _score_without_accord(task, cfg, [best, repaired], vote_mode="execution")
    return _single_solution(task, best, "b8_chase_sql_style")


def _solve_b9(task: Task, cfg: Config, llm, tracker, schema_text: str | None) -> Solution:
    del tracker
    extra = _few_shot_text(task) + (
        "Generate diverse SQL candidates, prefer stepwise decompositions when helpful, "
        "and use self-critique before finalizing.\n"
    )
    candidates = _generate_candidates(task, schema_text, llm, cfg.max_candidates, extra=extra)
    best = _score_without_accord(task, cfg, candidates, vote_mode="execution")
    if best.exec_result and best.exec_result.status != "ok":
        repaired = _repair_once(task, cfg, llm, best, schema_text, extra="Repair with both execution feedback and retrieved-example guidance.\n")
        best = _score_without_accord(task, cfg, [best, repaired], vote_mode="execution")
    return _single_solution(task, best, "b9_xiyan_sql_style")


def evaluate_baseline_variant(tasks: Iterable[Task], cfg: Config, variant: str, *, llm=None, llm_factory=None) -> Tuple[List[Solution], dict]:
    variant = variant.upper()
    solvers = {
        "B0": _solve_b0,
        "B1": _solve_b1,
        "B2": _solve_b2,
        "B3": _solve_b3,
        "B4": _solve_b4,
        "B5": _solve_b5,
        "B6": _solve_b6,
        "B7": _solve_b7,
        "B8": _solve_b8,
        "B9": _solve_b9,
    }
    try:
        solver = solvers[variant]
    except KeyError as exc:
        raise ValueError(f"unsupported baseline variant: {variant}") from exc
    return _make_task_solver(solver, tasks, cfg, llm=llm, llm_factory=llm_factory)


def run_baseline_suite(tasks: Iterable[Task], cfg: Config, *, llm=None, llm_factory=None) -> dict[str, dict]:
    task_list = list(tasks)
    results: dict[str, dict] = {}
    for variant in BASELINE_VARIANTS:
        _solutions, metrics = evaluate_baseline_variant(task_list, cfg, variant, llm=llm, llm_factory=llm_factory)
        results[variant] = metrics
    return results
