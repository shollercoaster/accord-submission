import pytest

from nl2sql.db.dialect import normalize_dialect
from nl2sql.db.duckdb import connect_duckdb
from nl2sql.db.sqlite import connect_sqlite


def test_normalize_dialect():
    assert normalize_dialect(" SQLite ") == "sqlite"


def test_connect_sqlite(sample_db):
    conn = connect_sqlite(sample_db)
    conn.close()


def test_connect_duckdb():
    # DuckDB creates database if missing, so just test connection works
    try:
        conn = connect_duckdb(":memory:")
        conn.close()
    except RuntimeError:
        pytest.skip("duckdb package not installed")
