from __future__ import annotations


def connect_duckdb(db_path: str):
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError("duckdb is not installed") from exc
    return duckdb.connect(db_path)
