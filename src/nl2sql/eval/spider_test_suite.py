from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

from ..contracts import Solution, Task
from .loaders import infer_db_path
from .metrics import bootstrap_ci95

_OFFICIAL_TEST_SUITE_REPO = "https://github.com/taoyds/test-suite-sql-eval"
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "nl2sql" / "test-suite-sql-eval"


def compute_test_suite_accuracy(
    tasks: Sequence[Task],
    solutions: Sequence[Solution],
    *,
    data_dir: str,
    repo_path: str | None = None,
    auto_fetch: bool = False,
    plug_value: bool = False,
    keep_distinct: bool = False,
) -> dict:
    available_cases = []
    task_solution_pairs = []
    solution_by_id = {solution.task_id: solution for solution in solutions}

    for task in tasks:
        solution = solution_by_id.get(task.task_id)
        if solution is None or not task.gold_sql:
            continue
        db_path = _resolve_base_db_path(task, data_dir)
        if db_path is None or not _has_test_suite_databases(db_path):
            continue
        task_solution_pairs.append((task, solution, db_path))

    if not task_solution_pairs:
        return {
            "test_suite_available": False,
            "test_suite_accuracy": None,
            "test_suite_accuracy_ci95": None,
            "test_suite_cases": 0,
        }

    repo = _ensure_repo(Path(repo_path) if repo_path else None, auto_fetch=auto_fetch)
    evaluator = _load_exec_evaluator(repo)

    flags: list[bool] = []
    for task, solution, db_path in task_solution_pairs:
        passed = bool(
            evaluator(
                str(db_path),
                solution.candidate.sql,
                task.gold_sql,
                plug_value,
                keep_distinct,
                False,
            )
        )
        flags.append(passed)
        available_cases.append(task.task_id)

    return {
        "test_suite_available": True,
        "test_suite_accuracy": sum(1 for flag in flags if flag) / len(flags) if flags else 0.0,
        "test_suite_accuracy_ci95": bootstrap_ci95([1.0 if flag else 0.0 for flag in flags]),
        "test_suite_cases": len(available_cases),
    }


def _resolve_base_db_path(task: Task, data_dir: str) -> Path | None:
    if task.db_path:
        return Path(task.db_path)
    if not task.db_id:
        return None
    try:
        return Path(infer_db_path(data_dir, task.db_id))
    except FileNotFoundError:
        return None


def _has_test_suite_databases(db_path: Path) -> bool:
    db_dir = db_path.parent
    sqlite_files = [path for path in db_dir.glob('*.sqlite') if path.is_file()]
    return len(sqlite_files) > 1


def _ensure_repo(repo_path: Path | None, *, auto_fetch: bool) -> Path:
    repo = repo_path or Path(os.getenv("NL2SQL_TEST_SUITE_REPO") or _DEFAULT_CACHE_DIR)
    if repo.exists():
        return repo
    if not auto_fetch:
        raise FileNotFoundError(f"Spider test-suite evaluator not found at {repo}")
    repo.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", _OFFICIAL_TEST_SUITE_REPO, str(repo)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return repo


def _load_exec_evaluator(repo_path: Path):
    module_path = repo_path / "exec_eval.py"
    if not module_path.exists():
        raise FileNotFoundError(f"exec_eval.py not found in {repo_path}")
    with _prepend_sys_path(str(repo_path)):
        _maybe_prepare_nltk()
        spec = importlib.util.spec_from_file_location("nl2sql_spider_exec_eval", module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"unable to load Spider test-suite evaluator from {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.eval_exec_match


@contextmanager
def _prepend_sys_path(path: str) -> Iterator[None]:
    sys.path.insert(0, path)
    try:
        yield
    finally:
        try:
            sys.path.remove(path)
        except ValueError:
            pass


def _maybe_prepare_nltk() -> None:
    try:
        import nltk  # type: ignore
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        import nltk  # type: ignore
        nltk.download("punkt", quiet=True)
    except ImportError:
        return
