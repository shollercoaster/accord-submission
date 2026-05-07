from __future__ import annotations

import json
import logging
import os
import warnings
from typing import Iterable, List, Tuple

from ..config import Config
from ..contracts import InteractTask, Solution, Task
from ..orchestrator import orchestrate
from ..usage import UsageTracker
from .loaders import infer_db_path, load_records, resolve_data_path
from .metrics import bootstrap_ci95, clause_fidelity, execution_match_details, repair_preservation_rate, repair_summary, success_rate, usage_summary
from ..tools.exec import check_exec_available


def _ensure_list(value) -> List[str]:
    if isinstance(value, list):
        return [str(item) for item in value if item is not None]
    if value is None:
        return []
    return [str(value)]


def _build_interaction_history(record: dict) -> List[str]:
    history: List[str] = []
    ambiguity = record.get("user_query_ambiguity") or {}
    critical = ambiguity.get("critical_ambiguity") or []
    for item in critical:
        term = item.get("term") if isinstance(item, dict) else None
        snippet = item.get("sql_snippet") if isinstance(item, dict) else None
        if term and snippet:
            history.append(f"clarify: {term} -> {snippet}")
    knowledge = record.get("knowledge_ambiguity") or []
    for item in knowledge:
        term = item.get("term") if isinstance(item, dict) else None
        snippet = item.get("sql_snippet") if isinstance(item, dict) else None
        if term and snippet and item.get("is_mask"):
            history.append(f"knowledge: {term} -> {snippet}")
    return history


def load_tasks(data_dir: str) -> List[InteractTask]:
    path = resolve_data_path(
        data_dir,
        candidates=[
            "mini_interact.jsonl",
            "mini_interact.json",
            "bird_interact.jsonl",
            "bird_interact.json",
            "mini_interact/mini_interact.jsonl",
            "dev.json",
        ],
    )
    records = load_records(path)
    tasks: List[InteractTask] = []
    for idx, record in enumerate(records):
        task_id = str(record.get("instance_id", record.get("id", record.get("task_id", idx))))
        question = record.get("amb_user_query") or record.get("question") or record.get("query") or ""
        db_id = record.get("selected_database") or record.get("db_id") or record.get("db") or ""
        dialect = (record.get("dialect") or "sqlite").lower()
        mode = record.get("mode") or record.get("interact_mode") or "c-interact"
        history = record.get("history")
        if history:
            history = _ensure_list(history)
        else:
            history = _build_interaction_history(record)
        db_path = record.get("db_path")
        if db_path is None and db_id and dialect in {"sqlite", "duckdb"}:
            db_path = infer_db_path(data_dir, db_id)
        sol_sqls = _ensure_list(record.get("sol_sql"))
        gold_sql = sol_sqls[0] if sol_sqls else None
        preprocess_sql = _ensure_list(record.get("preprocess_sql"))
        clean_up_sqls = _ensure_list(record.get("clean_up_sqls"))
        test_cases = record.get("test_cases") or []
        external_knowledge = record.get("external_knowledge") or []
        meta = {
            "preprocess_sql": preprocess_sql,
            "clean_up_sqls": clean_up_sqls,
            "sol_sqls": sol_sqls,
            "test_cases": test_cases,
            "conditions": record.get("conditions"),
            "external_knowledge": external_knowledge,
            "history": history,
        }
        tasks.append(
            InteractTask(
                task_id=task_id,
                question=question,
                db_id=db_id,
                dialect=dialect,
                mode=mode,
                history=history,
                db_path=db_path,
                gold_sql=gold_sql,
                meta=meta,
            )
        )
    return tasks


def evaluate(
    tasks: Iterable[InteractTask],
    cfg: Config,
    llm=None,
    tracker=None,
    llm_factory=None,
) -> Tuple[List[Solution], dict]:
    logger = logging.getLogger("nl2sql")
    solutions: List[Solution] = []
    flags: List[bool] = []
    clause_scores: List[float] = []
    task_trackers: List[UsageTracker] = []
    for task in tasks:
        base_task = Task(
            task_id=task.task_id,
            question=task.question,
            db_id=task.db_id,
            dialect=task.dialect,
            db_path=task.db_path,
            gold_sql=task.gold_sql,
            meta={
                "mode": task.mode,
                "history": task.history,
                "external_knowledge": task.meta.get("external_knowledge") if task.meta else None,
            },
        )
        schema_text = task.meta.get("schema_text") if task.meta else None
        if llm_factory is not None:
            task_tracker = UsageTracker(cfg.cost_cap_usd, cfg.wall_time_cap_s)
            task_trackers.append(task_tracker)
            task_llm = llm_factory(task_tracker)
            solution = orchestrate(base_task, cfg, llm=task_llm, tracker=task_tracker, schema_text=schema_text)
        else:
            solution = orchestrate(base_task, cfg, llm=llm, tracker=tracker, schema_text=schema_text)
        solutions.append(solution)
        if task.gold_sql and task.db_path:
            clause_scores.append(clause_fidelity(solution.candidate.sql, task.gold_sql))
            can_execute, reason = check_exec_available(task.dialect, task.db_path)
            if not can_execute:
                warnings.warn(f"success_rate skipped: {reason}", RuntimeWarning)
                flags.append(False)
            else:
                match, details = execution_match_details(
                    task.db_path,
                    solution.candidate.sql,
                    task.gold_sql,
                    task.dialect,
                )
                flags.append(match)
                if match:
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
    metrics = {
        "success_rate": success_rate(flags),
        "success_rate_ci95": bootstrap_ci95([1.0 if flag else 0.0 for flag in flags]),
        "clause_fidelity": sum(clause_scores) / len(clause_scores) if clause_scores else 0.0,
        "repair_preservation_rate": repair_preservation_rate(solutions),
    }
    metrics.update(usage_summary(task_trackers))
    metrics.update(repair_summary(solutions))
    return solutions, metrics


def write_submission(tasks: List[InteractTask], solutions: List[Solution], output_path: str) -> None:
    if len(tasks) != len(solutions):
        raise ValueError("tasks and solutions length mismatch")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for task, solution in zip(tasks, solutions):
            record = {
                "instance_id": task.task_id,
                "selected_database": task.db_id,
                "pred_sqls": [solution.candidate.sql],
                "sol_sql": task.meta.get("sol_sqls") if task.meta else [],
                "test_cases": task.meta.get("test_cases") if task.meta else [],
                "preprocess_sql": task.meta.get("preprocess_sql") if task.meta else [],
                "clean_up_sqls": task.meta.get("clean_up_sqls") if task.meta else [],
                "conditions": task.meta.get("conditions") if task.meta else None,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
