import json
import runpy
import sys


def test_run_module_main(tmp_path, sample_db, monkeypatch):
    record = {
        "id": "1",
        "question": "list items",
        "db_id": "sample",
        "dialect": "sqlite",
        "db_path": sample_db,
        "sql": "SELECT name FROM items",
    }
    dataset_path = tmp_path / "dev.json"
    dataset_path.write_text(json.dumps([record]))
    argv = [
        "nl2sql",
        "--dataset",
        "spider2_lite",
        "--data-dir",
        str(tmp_path),
        "--limit",
        "1",
        "--provider",
        "none",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_module("nl2sql", run_name="__main__")
