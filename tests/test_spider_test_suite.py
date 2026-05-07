from pathlib import Path

from nl2sql.contracts import Candidate, Decision, Solution, Task
from nl2sql.eval.spider_test_suite import compute_test_suite_accuracy


def _write_sqlite_marker(path: Path) -> None:
    path.write_bytes(b'SQLite format 3\x00')


def test_compute_test_suite_accuracy_uses_local_evaluator(tmp_path):
    repo_dir = tmp_path / 'repo'
    repo_dir.mkdir()
    (repo_dir / 'exec_eval.py').write_text(
        'def eval_exec_match(db, p_str, g_str, plug_value, keep_distinct, progress_bar_for_each_datapoint):\n'
        '    return int("correct" in p_str and db.endswith("sample.sqlite"))\n'
    )

    data_dir = tmp_path / 'spider'
    db_dir = data_dir / 'database' / 'sample'
    db_dir.mkdir(parents=True)
    _write_sqlite_marker(db_dir / 'sample.sqlite')
    _write_sqlite_marker(db_dir / 'suite1.sqlite')

    task = Task(
        task_id='1',
        question='list items',
        db_id='sample',
        dialect='sqlite',
        db_path=str(db_dir / 'sample.sqlite'),
        gold_sql='SELECT name FROM items',
    )
    solution = Solution(
        task_id='1',
        candidate=Candidate(candidate_id='c1', sql='SELECT correct FROM items'),
        decision=Decision(final_candidate_id='c1', confidence=1.0, stop_reason='test'),
    )

    metrics = compute_test_suite_accuracy([task], [solution], data_dir=str(data_dir), repo_path=str(repo_dir))

    assert metrics['test_suite_accuracy'] == 1.0
    assert metrics['test_suite_cases'] == 1
    assert metrics['test_suite_available'] is True


def test_compute_test_suite_accuracy_reports_unavailable_without_suite_dbs(tmp_path):
    repo_dir = tmp_path / 'repo'
    repo_dir.mkdir()
    (repo_dir / 'exec_eval.py').write_text('def eval_exec_match(*args, **kwargs):\n    return 1\n')

    data_dir = tmp_path / 'spider'
    db_dir = data_dir / 'database' / 'sample'
    db_dir.mkdir(parents=True)
    _write_sqlite_marker(db_dir / 'sample.sqlite')

    task = Task(
        task_id='1',
        question='list items',
        db_id='sample',
        dialect='sqlite',
        db_path=str(db_dir / 'sample.sqlite'),
        gold_sql='SELECT name FROM items',
    )
    solution = Solution(
        task_id='1',
        candidate=Candidate(candidate_id='c1', sql='SELECT name FROM items'),
        decision=Decision(final_candidate_id='c1', confidence=1.0, stop_reason='test'),
    )

    metrics = compute_test_suite_accuracy([task], [solution], data_dir=str(data_dir), repo_path=str(repo_dir))

    assert metrics['test_suite_available'] is False
    assert metrics['test_suite_accuracy'] is None
