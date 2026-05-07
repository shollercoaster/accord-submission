import json
import sys

from nl2sql.cli import main


def test_cli_main_spider2_lite(tmp_path, sample_db, capsys, monkeypatch):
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
    main()
    captured = capsys.readouterr()
    assert "execution_accuracy" in captured.out
