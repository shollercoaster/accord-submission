from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from ..contracts import Solution, Task


@dataclass(frozen=True)
class FaithfulnessLabel:
    task_id: str
    accord_faithful: bool
    notes: str = ""
    adjudicator: str = ""


def load_faithfulness_labels(path: str | Path) -> dict[str, FaithfulnessLabel]:
    source = Path(path)
    text = source.read_text(encoding="utf-8").strip()
    if not text:
        return {}

    rows: list[dict] = []
    if source.suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        if isinstance(payload, dict):
            payload = payload.get("labels", [])
        rows = list(payload)

    labels: dict[str, FaithfulnessLabel] = {}
    for row in rows:
        task_id = str(row.get("task_id", ""))
        if not task_id:
            continue
        labels[task_id] = FaithfulnessLabel(
            task_id=task_id,
            accord_faithful=bool(row.get("accord_faithful")),
            notes=str(row.get("notes", "")),
            adjudicator=str(row.get("adjudicator", "")),
        )
    return labels


def build_adjudication_records(tasks: Sequence[Task], solutions: Sequence[Solution]) -> list[dict]:
    solution_by_id = {solution.task_id: solution for solution in solutions}
    records: list[dict] = []
    for task in tasks:
        solution = solution_by_id.get(task.task_id)
        if solution is None:
            continue
        accord = solution.spec
        records.append(
            {
                "task_id": task.task_id,
                "question": task.question,
                "db_id": task.db_id,
                "gold_sql": task.gold_sql,
                "predicted_sql": solution.candidate.sql,
                "decision": {
                    "candidate_id": solution.decision.final_candidate_id,
                    "confidence": solution.decision.confidence,
                    "stop_reason": solution.decision.stop_reason,
                },
                "accord": {
                    "intent_summary": accord.intent_summary if accord else "",
                    "select": [expr.alias or expr.column for expr in accord.select] if accord else [],
                    "from_tables": list(accord.from_tables) if accord else [],
                    "joins": [join.table for join in accord.joins] if accord else [],
                    "group_by": list(accord.group_by) if accord else [],
                    "order_by": [order.column for order in accord.order_by] if accord else [],
                    "assumptions": list(accord.assumptions) if accord else [],
                    "ambiguities": [ambiguity.issue for ambiguity in accord.ambiguities] if accord else [],
                },
            }
        )
    return records


def write_adjudication_records(path: str | Path, tasks: Sequence[Task], solutions: Sequence[Solution]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(build_adjudication_records(tasks, solutions), indent=2), encoding="utf-8")


def compute_faithfulness_metrics(
    tasks: Sequence[Task],
    solutions: Sequence[Solution],
    labels: Mapping[str, FaithfulnessLabel],
    *,
    execution_flags: Mapping[str, bool] | None = None,
) -> dict:
    solution_by_id = {solution.task_id: solution for solution in solutions}
    execution_flags = execution_flags or {}

    valid = 0
    faithful = 0
    faithful_and_wrong = 0
    labeled = 0

    for task in tasks:
        solution = solution_by_id.get(task.task_id)
        if solution is not None and solution.spec is not None:
            valid += 1
        label = labels.get(task.task_id)
        if label is None:
            continue
        labeled += 1
        if label.accord_faithful:
            faithful += 1
            if execution_flags.get(task.task_id) is False:
                faithful_and_wrong += 1

    total = len(tasks)
    return {
        "accord_validity_rate": valid / total if total else 0.0,
        "accord_faithfulness_rate": faithful / labeled if labeled else 0.0,
        "accord_faithful_but_sql_wrong_rate": faithful_and_wrong / faithful if faithful else 0.0,
        "faithfulness_labeled_cases": labeled,
    }
