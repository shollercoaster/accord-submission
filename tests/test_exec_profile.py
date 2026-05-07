from nl2sql.tools.exec import fingerprint_result, run_sql
from nl2sql.tools.profile import profile_column, sample_values


def test_run_sql_basic(sample_db):
    result = run_sql(sample_db, "SELECT name FROM items", timeout_s=5)
    assert result.status == "ok"
    assert result.row_count == 3
    assert result.columns == ["name"]


def test_run_sql_limit(sample_db):
    result = run_sql(sample_db, "SELECT name FROM items", timeout_s=5, row_limit=1)
    assert result.status == "ok"
    assert result.row_count == 1


def test_run_sql_cte_limit(sample_db):
    sql = "WITH filtered AS (SELECT name FROM items) SELECT name FROM filtered"
    result = run_sql(sample_db, sql, timeout_s=5, row_limit=1)
    assert result.status == "ok"
    assert result.row_count == 1


def test_fingerprint_result():
    columns = ["a", "b"]
    rows = [["1", "2"], ["3", "4"]]
    fp1 = fingerprint_result(columns, rows)
    fp2 = fingerprint_result(columns, rows)
    assert fp1 == fp2


def test_profile_and_sample(sample_db):
    values = sample_values(sample_db, "items", "name", k=2)
    assert len(values) <= 2
    stats = profile_column(sample_db, "items", "value")
    assert "row_count" in stats
