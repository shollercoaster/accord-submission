from __future__ import annotations

import logging
import warnings
from typing import Dict, Iterable, List, Tuple

from ..config import Config
from ..contracts import Solution, Task
from ..orchestrator import orchestrate
from ..usage import UsageTracker
from .loaders import infer_db_path, load_records, resolve_data_path
from .metrics import bootstrap_ci95, clause_fidelity, execution_match_details, repair_preservation_rate, repair_summary, usage_summary
from ..tools.exec import check_exec_available


def load_tasks(data_dir: str, split: str = "dev") -> List[Task]:
    """Load Spider 1.0 tasks.
    
    Args:
        data_dir: Path to Spider dataset directory
        split: One of "train", "dev", or "train_spider" (default: "dev")
    """
    candidates = [
        f"{split}.json",
        f"{split}_spider.json",
        "dev.json",
    ]
    path = resolve_data_path(data_dir, candidates=candidates)
    records = load_records(path)
    tasks: List[Task] = []
    for idx, record in enumerate(records):
        task_id = str(record.get("id", record.get("task_id", idx)))
        question = record.get("question") or record.get("query") or ""
        db_id = record.get("db_id") or record.get("db") or ""
        dialect = "sqlite"
        db_path = record.get("db_path")
        if db_path is None and db_id:
            try:
                db_path = infer_db_path(data_dir, db_id)
            except FileNotFoundError:
                db_path = None
        gold_sql = (
            record.get("query")
            or record.get("SQL")
            or record.get("sql")
            or record.get("gold_sql")
        )
        hardness = record.get("hardness") or record.get("difficulty") or ""
        meta = {
            "hardness": hardness,
            "difficulty": hardness,
            "index": idx,
        }
        tasks.append(
            Task(
                task_id=task_id,
                question=question,
                db_id=db_id,
                dialect=dialect,
                db_path=db_path,
                gold_sql=gold_sql,
                meta=meta,
            )
        )
    return tasks


def evaluate(
    tasks: Iterable[Task],
    cfg: Config,
    llm=None,
    tracker=None,
    llm_factory=None,
    *,
    data_dir: str | None = None,
    test_suite_repo_path: str | None = None,
    auto_fetch_test_suite: bool = False,
) -> Tuple[List[Solution], dict]:
    logger = logging.getLogger("nl2sql")
    task_list = list(tasks)
    solutions: List[Solution] = []
    ex_flags: List[bool] = []
    clause_scores: List[float] = []
    by_hardness: Dict[str, List[bool]] = {"easy": [], "medium": [], "hard": [], "extra": []}
    task_trackers: List[UsageTracker] = []
    for task in task_list:
        if llm_factory is not None:
            task_tracker = UsageTracker(cfg.cost_cap_usd, cfg.wall_time_cap_s)
            task_trackers.append(task_tracker)
            task_llm = llm_factory(task_tracker)
            solution = orchestrate(task, cfg, llm=task_llm, tracker=task_tracker)
        else:
            solution = orchestrate(task, cfg, llm=llm, tracker=tracker)
        solutions.append(solution)
        if task.gold_sql and task.db_path:
            clause_scores.append(clause_fidelity(solution.candidate.sql, task.gold_sql))
            can_execute, reason = check_exec_available(task.dialect, task.db_path)
            if not can_execute:
                warnings.warn(f"evaluation skipped: {reason}", RuntimeWarning)
                ex_flags.append(False)
            else:
                ex, details = execution_match_details(
                    task.db_path,
                    solution.candidate.sql,
                    task.gold_sql,
                    task.dialect,
                )
                ex_flags.append(ex)
                if ex:
                    logger.info(
                        "execution match ✅ task_id=%s predicted_sql=%s gold_sql=%s",
                        task.task_id,
                        solution.candidate.sql,
                        task.gold_sql,
                    )
                else:
                    logger.info(
                        "execution match ❌ task_id=%s predicted_sql=%s gold_sql=%s",
                        task.task_id,
                        solution.candidate.sql,
                        task.gold_sql,
                    )
                hardness = (task.meta.get("hardness") or "").lower()
                if hardness in by_hardness:
                    by_hardness[hardness].append(ex)
        else:
            ex_flags.append(False)
    metrics = {
        "execution_accuracy": sum(1 for f in ex_flags if f) / len(ex_flags) if ex_flags else 0.0,
        "execution_accuracy_ci95": bootstrap_ci95([1.0 if flag else 0.0 for flag in ex_flags]),
        "clause_fidelity": sum(clause_scores) / len(clause_scores) if clause_scores else 0.0,
        "repair_preservation_rate": repair_preservation_rate(solutions),
        "by_hardness": {
            h: sum(items) / len(items) if items else 0.0
            for h, items in by_hardness.items()
        },
    }
    metrics.update(usage_summary(task_trackers))
    metrics.update(repair_summary(solutions))
    if data_dir:
        try:
            from .spider_test_suite import compute_test_suite_accuracy

            metrics.update(
                compute_test_suite_accuracy(
                    task_list,
                    solutions,
                    data_dir=data_dir,
                    repo_path=test_suite_repo_path,
                    auto_fetch=auto_fetch_test_suite,
                )
            )
        except Exception as exc:
            logger.warning("Spider test-suite evaluation unavailable: %s", exc)
    return solutions, metrics
