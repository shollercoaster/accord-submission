from __future__ import annotations

import json
import logging
import os
import warnings
from typing import Dict, Iterable, List, Tuple

from ..config import Config
from ..contracts import Solution, Task
from ..orchestrator import orchestrate
from ..usage import UsageTracker
from .loaders import infer_db_path, load_records, resolve_data_path
from .metrics import bootstrap_ci95, clause_fidelity, execution_match_details, r_ves, repair_preservation_rate, repair_summary, soft_f1, usage_summary
from ..tools.exec import check_exec_available


def _infer_dialect(path: str, record: dict) -> str:
    if record.get("dialect"):
        return str(record.get("dialect")).lower()
    lowered = path.lower()
    if "mysql" in lowered:
        return "mysql"
    if "postgres" in lowered or "pg" in lowered:
        return "postgresql"
    return "sqlite"


def load_tasks(data_dir: str) -> List[Task]:
    path = resolve_data_path(
        data_dir,
        candidates=[
            "mini_dev_data/mini_dev_sqlite.json",
            "mini_dev_data/mini_dev_mysql.json",
            "mini_dev_data/mini_dev_postgresql.json",
            "mini_dev_sqlite.json",
            "mini_dev_mysql.json",
            "mini_dev_postgresql.json",
            "bird_mini_dev.json",
            "dev.json",
        ],
    )
    records = load_records(path)
    tasks: List[Task] = []
    for idx, record in enumerate(records):
        task_id = str(record.get("id", record.get("task_id", idx)))
        question = record.get("question") or record.get("query") or ""
        db_id = record.get("db_id") or record.get("db") or ""
        dialect = _infer_dialect(path, record)
        db_path = record.get("db_path")
        if db_path is None and db_id and dialect in {"sqlite", "duckdb"}:
            try:
                db_path = infer_db_path(data_dir, db_id)
            except FileNotFoundError:
                db_path = None
        gold_sql = (
            record.get("SQL")
            or record.get("sql")
            or record.get("gold_sql")
            or record.get("query_sql")
        )
        difficulty = record.get("difficulty") or record.get("hardness") or ""
        evidence = record.get("evidence") or record.get("external_knowledge")
        meta = {
            "difficulty": difficulty,
            "evidence": evidence,
            "external_knowledge": evidence,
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
) -> Tuple[List[Solution], dict]:
    logger = logging.getLogger("nl2sql")
    solutions: List[Solution] = []
    ex_flags: List[bool] = []
    soft_f1_scores: List[float] = []
    r_ves_scores: List[float] = []
    clause_scores: List[float] = []
    by_diff: Dict[str, List[Dict[str, float]]] = {"simple": [], "moderate": [], "challenging": []}
    task_trackers: List[UsageTracker] = []
    for task in tasks:
        schema_text = task.meta.get("schema_text") if task.meta else None
        if llm_factory is not None:
            task_tracker = UsageTracker(cfg.cost_cap_usd, cfg.wall_time_cap_s)
            task_trackers.append(task_tracker)
            task_llm = llm_factory(task_tracker)
            solution = orchestrate(task, cfg, llm=task_llm, tracker=task_tracker, schema_text=schema_text)
        else:
            solution = orchestrate(task, cfg, llm=llm, tracker=tracker, schema_text=schema_text)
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
                        "execution match ✅ task_id=%s candidate=%s predicted_sql=%s gold_sql=%s",
                        task.task_id,
                        solution.candidate.candidate_id,
                        solution.candidate.sql,
                        task.gold_sql,
                    )
                elif details:
                    logger.info(
                        "execution match ❌ task_id=%s candidate=%s predicted_sql=%s gold_sql=%s",
                        task.task_id,
                        solution.candidate.candidate_id,
                        solution.candidate.sql,
                        task.gold_sql,
                    )
                    logger.debug(
                        "execution diff task_id=%s rows_pred=%s rows_gold=%s extra=%s missing=%s",
                        task.task_id,
                        details.get("pred_rows"),
                        details.get("gold_rows"),
                        details.get("extra_rows"),
                        details.get("missing_rows"),
                    )
                from ..tools.exec import run_sql

                pred = solution.candidate.exec_result
                gold_exec = run_sql(task.db_path, task.gold_sql, timeout_s=30, dialect=task.dialect)
                if pred is not None and gold_exec.status == "ok" and pred.status == "ok":
                    f1_score = soft_f1(pred.sample_rows, gold_exec.sample_rows)
                    ves_score = r_ves(task.db_path, solution.candidate.sql, task.gold_sql, dialect=task.dialect)
                    soft_f1_scores.append(f1_score)
                    r_ves_scores.append(ves_score)
                    diff = task.meta.get("difficulty", "").lower()
                    if diff in by_diff:
                        by_diff[diff].append({
                            "soft_f1": f1_score,
                            "r_ves": ves_score,
                            "ex": 1.0 if ex else 0.0,
                        })
        else:
            ex_flags.append(False)
    metrics = {
        "execution_accuracy": sum(1 for f in ex_flags if f) / len(ex_flags) if ex_flags else 0.0,
        "execution_accuracy_ci95": bootstrap_ci95([1.0 if flag else 0.0 for flag in ex_flags]),
        "clause_fidelity": sum(clause_scores) / len(clause_scores) if clause_scores else 0.0,
        "repair_preservation_rate": repair_preservation_rate(solutions),
        "soft_f1": sum(soft_f1_scores) / len(soft_f1_scores) if soft_f1_scores else 0.0,
        "r_ves": sum(r_ves_scores) / len(r_ves_scores) if r_ves_scores else 0.0,
        "by_difficulty": {
            diff: {
                "execution_accuracy": sum(1 for item in items if item["ex"]) / len(items) if items else 0.0,
                "soft_f1": sum(item["soft_f1"] for item in items) / len(items) if items else 0.0,
                "r_ves": sum(item["r_ves"] for item in items) / len(items) if items else 0.0,
            }
            for diff, items in by_diff.items()
        },
    }
    metrics.update(usage_summary(task_trackers))
    metrics.update(repair_summary(solutions))
    return solutions, metrics


def write_submission(tasks: List[Task], solutions: List[Solution], output_path: str) -> None:
    if len(tasks) != len(solutions):
        raise ValueError("tasks and solutions length mismatch")
    payload = {}
    for idx, (task, solution) in enumerate(zip(tasks, solutions)):
        key = str(task.meta.get("index", idx))
        payload[key] = f"{solution.candidate.sql}\t----- bird -----\t{task.db_id}"
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
