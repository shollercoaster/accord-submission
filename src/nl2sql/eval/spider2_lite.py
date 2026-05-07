from __future__ import annotations

import os
import warnings
from typing import Iterable, List, Tuple

import logging

from ..config import Config
from ..contracts import Solution, Task
from ..orchestrator import orchestrate
from ..usage import UsageTracker
from .loaders import infer_db_path, infer_doc_path, load_records, load_text_snippet, resolve_data_path
from .metrics import bootstrap_ci95, clause_fidelity, execution_match_details, repair_preservation_rate, repair_summary, usage_summary
from ..tools.exec import check_exec_available


def _infer_dialect(instance_id: str, record_dialect: str) -> str:
    if record_dialect:
        return record_dialect.lower()
    lowered = instance_id.lower()
    if lowered.startswith("local"):
        return "sqlite"
    if lowered.startswith("sf"):
        return "snowflake"
    if lowered.startswith(("bq", "ga")):
        return "bigquery"
    return "sqlite"


def _resolve_schema_text(data_dir: str, record: dict, dialect: str = "") -> str | None:
    schema_text = record.get("schema_text") or record.get("schema") or record.get("db_schema")
    if schema_text:
        return str(schema_text)
    schema_path = record.get("schema_path") or record.get("schema_file")
    if schema_path:
        candidate = schema_path
        if not os.path.isabs(candidate):
            candidate = os.path.join(data_dir, candidate)
        return load_text_snippet(candidate)
    
    # Try to find DDL in resource/databases/{dialect}/{db_id}/
    db_id = record.get("db_id") or record.get("db") or ""
    if db_id and dialect:
        # Look for DDL.csv or schema files in the database directory
        db_base = os.path.join(data_dir, "resource", "databases", dialect, db_id)
        if os.path.isdir(db_base):
            # Check for DDL.csv in subdirectories (e.g., bigquery-public-data.ga4_obfuscated_sample_ecommerce/)
            for subdir in os.listdir(db_base):
                ddl_path = os.path.join(db_base, subdir, "DDL.csv")
                if os.path.isfile(ddl_path):
                    return load_text_snippet(ddl_path)
                # Also check for .sql or .md schema files
                for ext in [".sql", ".md", ".txt"]:
                    schema_file = os.path.join(db_base, subdir, f"schema{ext}")
                    if os.path.isfile(schema_file):
                        return load_text_snippet(schema_file)
    return None


def load_tasks(data_dir: str) -> List[Task]:
    path = resolve_data_path(
        data_dir,
        candidates=[
            "spider2-lite.jsonl",
            "spider2-lite.json",
            "spider2_lite.jsonl",
            "spider2_lite.json",
            "spider2-lite/spider2-lite.jsonl",
            "spider2-lite/spider2-lite.json",
            "dev.json",
            "data.json",
        ],
    )
    records = load_records(path)
    tasks: List[Task] = []
    for idx, record in enumerate(records):
        instance_id = str(record.get("instance_id", record.get("id", record.get("task_id", idx))))
        question = record.get("question") or record.get("query") or ""
        db_id = record.get("db_id") or record.get("db") or ""
        dialect = _infer_dialect(instance_id, str(record.get("dialect") or ""))
        db_path = record.get("db_path")
        if db_path is None and db_id and dialect in {"sqlite", "duckdb"}:
            try:
                db_path = infer_db_path(data_dir, db_id)
            except FileNotFoundError:
                db_path = None
        elif db_path is None and db_id and dialect in {"bigquery", "snowflake", "postgres", "postgresql", "mysql"}:
            # Remote backends still need a per-task execution target. For benchmark
            # datasets this is typically the logical dataset/database name rather
            # than a filesystem path.
            db_path = db_id
        gold_sql = record.get("sql") or record.get("gold_sql") or record.get("query_sql")
        # If not in record, try loading from gold_sql directory
        if not gold_sql:
            gold_sql_path = os.path.join(data_dir, "gold_sql", f"{instance_id}.sql")
            if os.path.isfile(gold_sql_path):
                with open(gold_sql_path, "r") as f:
                    gold_sql = f.read().strip()
        knowledge_name = record.get("external_knowledge")
        knowledge_path = None
        knowledge_text = None
        if isinstance(knowledge_name, list):
            knowledge_text = "\n".join(str(item) for item in knowledge_name)
        else:
            knowledge_path = infer_doc_path(data_dir, knowledge_name)
            knowledge_text = load_text_snippet(knowledge_path)
        schema_text = _resolve_schema_text(data_dir, record, dialect)
        meta = {
            "external_knowledge": knowledge_text,
            "external_knowledge_path": knowledge_path,
            "schema_text": schema_text,
        }
        tasks.append(
            Task(
                task_id=instance_id,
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
    flags: List[bool] = []
    clause_scores: List[float] = []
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
                warnings.warn(f"execution_accuracy skipped: {reason}", RuntimeWarning)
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
        "execution_accuracy": sum(1 for f in flags if f) / len(flags) if flags else 0.0,
        "execution_accuracy_ci95": bootstrap_ci95([1.0 if flag else 0.0 for flag in flags]),
        "clause_fidelity": sum(clause_scores) / len(clause_scores) if clause_scores else 0.0,
        "repair_preservation_rate": repair_preservation_rate(solutions),
    }
    metrics.update(usage_summary(task_trackers))
    metrics.update(repair_summary(solutions))
    return solutions, metrics


def write_submission(solutions: Iterable[Solution], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for solution in solutions:
        file_path = os.path.join(output_dir, f"{solution.task_id}.sql")
        with open(file_path, "w", encoding="utf-8") as handle:
            handle.write(solution.candidate.sql)
