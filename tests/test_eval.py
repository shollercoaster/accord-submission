import json

from nl2sql.config import Config
from nl2sql.eval import bird_interact, bird_minidev, spider2_lite


def _write_dataset(path, record):
    path.write_text(json.dumps([record]))


def test_spider2_lite_eval(tmp_path, sample_db):
    data_dir = tmp_path
    record = {
        "id": "1",
        "question": "list items",
        "db_id": "sample",
        "dialect": "sqlite",
        "db_path": sample_db,
        "sql": "SELECT name FROM items",
    }
    dataset_path = data_dir / "dev.json"
    _write_dataset(dataset_path, record)
    tasks = spider2_lite.load_tasks(str(data_dir))
    _, metrics = spider2_lite.evaluate(tasks, Config(max_candidates=1, max_rounds=1))
    assert "execution_accuracy" in metrics
    assert "execution_accuracy_ci95" in metrics
    assert "avg_total_tokens" in metrics
    assert "clause_fidelity" in metrics
    assert "repair_preservation_rate" in metrics


def test_bird_minidev_eval(tmp_path, sample_db):
    data_dir = tmp_path
    record = {
        "id": "1",
        "question": "list items",
        "db_id": "sample",
        "dialect": "sqlite",
        "db_path": sample_db,
        "sql": "SELECT name FROM items",
        "difficulty": "simple",
    }
    dataset_path = data_dir / "dev.json"
    _write_dataset(dataset_path, record)
    tasks = bird_minidev.load_tasks(str(data_dir))
    _, metrics = bird_minidev.evaluate(tasks, Config(max_candidates=1, max_rounds=1))
    assert "soft_f1" in metrics
    assert "r_ves" in metrics
    assert "execution_accuracy_ci95" in metrics
    assert "avg_total_tokens" in metrics
    assert "clause_fidelity" in metrics
    assert "repair_preservation_rate" in metrics


def test_bird_interact_eval(tmp_path, sample_db):
    data_dir = tmp_path
    record = {
        "id": "1",
        "question": "list items",
        "db_id": "sample",
        "dialect": "sqlite",
        "db_path": sample_db,
        "sql": "SELECT name FROM items",
        "mode": "c-interact",
        "history": ["user: list items"],
    }
    dataset_path = data_dir / "dev.json"
    _write_dataset(dataset_path, record)
    tasks = bird_interact.load_tasks(str(data_dir))
    _, metrics = bird_interact.evaluate(tasks, Config(max_candidates=1, max_rounds=1))
    assert "success_rate" in metrics
    assert "success_rate_ci95" in metrics
    assert "avg_total_tokens" in metrics
    assert "clause_fidelity" in metrics
    assert "repair_preservation_rate" in metrics
