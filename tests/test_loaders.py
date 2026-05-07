import json

from nl2sql.eval.loaders import infer_db_path, load_records, resolve_data_path


def test_load_records_json(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(json.dumps([{"id": 1, "question": "q"}]))
    records = load_records(str(path))
    assert records[0]["question"] == "q"


def test_resolve_data_path(tmp_path):
    path = tmp_path / "dev.json"
    path.write_text("[]")
    resolved = resolve_data_path(str(tmp_path), ["dev.json"])
    assert resolved.endswith("dev.json")


def test_infer_db_path(tmp_path):
    db_dir = tmp_path / "database" / "sample"
    db_dir.mkdir(parents=True)
    db_path = db_dir / "sample.sqlite"
    db_path.write_text("")
    resolved = infer_db_path(str(tmp_path), "sample")
    assert resolved.endswith("sample.sqlite")
