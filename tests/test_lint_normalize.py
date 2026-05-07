from nl2sql.tools.lint import lint_sql
from nl2sql.tools.normalize import (
    detect_compact_date_columns,
    normalize_sql,
    rewrite_compact_date_predicates,
)


def test_lint_sql_forbidden():
    issues = lint_sql("DROP TABLE items", "sqlite")
    assert any("forbidden" in issue for issue in issues)


def test_normalize_sql():
    assert normalize_sql("SELECT * FROM items;", "sqlite") == "SELECT * FROM items"


def test_normalize_sql_preserves_backticks():
    assert normalize_sql("SELECT `name` FROM items;", "sqlite") == "SELECT `name` FROM items"


def test_detect_compact_date_columns_yyyymm():
    samples = {"yearmonth.Date": ["201201", "201202", "201312"]}
    assert detect_compact_date_columns(samples) == {"yearmonth.Date": "YYYYMM"}


def test_detect_compact_date_columns_yyyymmdd():
    samples = {"calendar.day": ["20120101", "20120102"]}
    assert detect_compact_date_columns(samples) == {"calendar.day": "YYYYMMDD"}


def test_detect_compact_date_columns_yyyy():
    samples = {"f.year": ["2010", "2011", "2012"]}
    assert detect_compact_date_columns(samples) == {"f.year": "YYYY"}


def test_detect_compact_date_columns_skips_iso_dates():
    # ISO timestamps must not be flagged as compact dates (regression guard
    # for transactions_1k.Date which stores '2012-08-24 21:20:00').
    samples = {"transactions_1k.Date": ["2012-08-24 21:20:00", "2013-01-02 00:00:00"]}
    assert detect_compact_date_columns(samples) == {}


def test_detect_compact_date_columns_skips_mixed_lengths():
    samples = {"mixed.col": ["201201", "20120201"]}
    assert detect_compact_date_columns(samples) == {}


def test_detect_compact_date_columns_handles_none_and_blanks():
    samples = {"yearmonth.Date": [None, "", "201201", "201202"]}
    assert detect_compact_date_columns(samples) == {"yearmonth.Date": "YYYYMM"}


def test_detect_compact_date_columns_empty_input():
    assert detect_compact_date_columns(None) == {}
    assert detect_compact_date_columns({}) == {}
    assert detect_compact_date_columns({"empty.col": []}) == {}


def test_rewrite_compact_date_strftime_year_yyyymm_round_trip():
    samples = {"yearmonth.Date": ["201201", "201202", "201312"]}
    detected = detect_compact_date_columns(samples)
    sql = "SELECT * FROM yearmonth WHERE strftime('%Y', Date) = '2012'"
    rewritten = rewrite_compact_date_predicates(sql, list(detected.keys()))
    assert rewritten == "SELECT * FROM yearmonth WHERE SUBSTR(Date, 1, 4) = '2012'"


def test_rewrite_compact_date_between_iso_yyyymm():
    samples = {"yearmonth.Date": ["201308", "201309", "201311"]}
    detected = detect_compact_date_columns(samples)
    sql = (
        "SELECT * FROM yearmonth WHERE Date "
        "BETWEEN '2013-08-01' AND '2013-11-30'"
    )
    rewritten = rewrite_compact_date_predicates(sql, list(detected.keys()))
    assert rewritten == (
        "SELECT * FROM yearmonth WHERE Date BETWEEN '201308' AND '201311'"
    )


# ---------------------------------------------------------------------------
# Format-aware month/day extraction rewrites. Tests use synthetic table names
# (``events.period``, ``logs.day``, ``t.dt``) — no benchmark-specific schema.
# ---------------------------------------------------------------------------


def test_rewrite_strftime_month_yyyymm_projection():
    samples = {"events.period": ["202301", "202302", "202312"]}
    detected = detect_compact_date_columns(samples)
    sql = (
        "SELECT strftime('%m', period) AS PeakMonth FROM events "
        "GROUP BY strftime('%m', period)"
    )
    rewritten = rewrite_compact_date_predicates(sql, detected)
    assert rewritten == (
        "SELECT SUBSTR(period, 5, 2) AS PeakMonth FROM events "
        "GROUP BY SUBSTR(period, 5, 2)"
    )


def test_rewrite_strftime_month_yyyymm_equality():
    samples = {"events.period": ["202301", "202302"]}
    detected = detect_compact_date_columns(samples)
    sql = "SELECT * FROM events WHERE strftime('%m', period) = '03'"
    rewritten = rewrite_compact_date_predicates(sql, detected)
    assert rewritten == "SELECT * FROM events WHERE SUBSTR(period, 5, 2) = '03'"


def test_rewrite_strftime_month_yyyymmdd():
    samples = {"logs.day": ["20230101", "20230615"]}
    detected = detect_compact_date_columns(samples)
    sql = "SELECT strftime('%m', day) FROM logs WHERE strftime('%m', day) = '06'"
    rewritten = rewrite_compact_date_predicates(sql, detected)
    assert rewritten == (
        "SELECT SUBSTR(day, 5, 2) FROM logs WHERE SUBSTR(day, 5, 2) = '06'"
    )


def test_rewrite_strftime_day_yyyymmdd():
    samples = {"logs.day": ["20230101", "20230615"]}
    detected = detect_compact_date_columns(samples)
    sql = "SELECT strftime('%d', day) FROM logs WHERE strftime('%d', day) = '15'"
    rewritten = rewrite_compact_date_predicates(sql, detected)
    assert rewritten == (
        "SELECT SUBSTR(day, 7, 2) FROM logs WHERE SUBSTR(day, 7, 2) = '15'"
    )


def test_rewrite_strftime_day_yyyymm_is_noop():
    # YYYYMM has no day component — the rewriter must NOT emit SUBSTR(.., 7, 2).
    samples = {"events.period": ["202301", "202302"]}
    detected = detect_compact_date_columns(samples)
    sql = "SELECT strftime('%d', period) FROM events"
    rewritten = rewrite_compact_date_predicates(sql, detected)
    assert rewritten == sql


def test_rewrite_strftime_year_month_equality_yyyymm():
    # Equality form: drop the dash, compare directly against the YYYYMM column.
    samples = {"events.period": ["202301", "202302"]}
    detected = detect_compact_date_columns(samples)
    sql = "SELECT * FROM events WHERE strftime('%Y-%m', period) = '2023-05'"
    rewritten = rewrite_compact_date_predicates(sql, detected)
    assert rewritten == "SELECT * FROM events WHERE period = '202305'"


def test_rewrite_strftime_year_month_projection_yyyymm():
    samples = {"events.period": ["202301", "202302"]}
    detected = detect_compact_date_columns(samples)
    sql = "SELECT strftime('%Y-%m', period) AS ym FROM events"
    rewritten = rewrite_compact_date_predicates(sql, detected)
    assert rewritten == (
        "SELECT SUBSTR(period, 1, 4) || '-' || SUBSTR(period, 5, 2) AS ym FROM events"
    )


def test_rewrite_strftime_year_month_equality_yyyymmdd():
    # For YYYYMMDD the equality must compare the YYYYMM prefix via SUBSTR,
    # not the whole column (otherwise we'd compare an 8-char column to a
    # 6-char literal and never match).
    samples = {"logs.day": ["20230101", "20230615"]}
    detected = detect_compact_date_columns(samples)
    sql = "SELECT * FROM logs WHERE strftime('%Y-%m', day) = '2023-06'"
    rewritten = rewrite_compact_date_predicates(sql, detected)
    assert rewritten == (
        "SELECT * FROM logs WHERE SUBSTR(day, 1, 6) = '202306'"
    )


def test_rewrite_strftime_year_projection_with_alias_qualifier():
    # Column qualifier handling: ``t.dt`` should be matched even when the
    # detection key is bare or a different table alias.
    samples = {"events.period": ["202301", "202302"]}
    detected = detect_compact_date_columns(samples)
    sql = "SELECT strftime('%Y', t.period) FROM events AS t"
    rewritten = rewrite_compact_date_predicates(sql, detected)
    assert rewritten == "SELECT SUBSTR(t.period, 1, 4) FROM events AS t"


def test_rewrite_skips_columns_not_in_targets():
    # The function must not touch strftime calls against columns that aren't
    # in the targets dict — even if the literal looks like a compact date.
    sql = "SELECT strftime('%m', other_col) FROM tbl WHERE strftime('%m', other_col) = '01'"
    rewritten = rewrite_compact_date_predicates(sql, {"events.period": "YYYYMM"})
    assert rewritten == sql


def test_rewrite_between_iso_yyyymmdd():
    samples = {"logs.day": ["20230101", "20230615"]}
    detected = detect_compact_date_columns(samples)
    sql = "SELECT * FROM logs WHERE day BETWEEN '2023-01-01' AND '2023-06-30'"
    rewritten = rewrite_compact_date_predicates(sql, detected)
    assert rewritten == (
        "SELECT * FROM logs WHERE day BETWEEN '20230101' AND '20230630'"
    )


def test_rewrite_compare_iso_yyyymmdd():
    samples = {"logs.day": ["20230101", "20230615"]}
    detected = detect_compact_date_columns(samples)
    sql = "SELECT * FROM logs WHERE day >= date('2023-06-01')"
    rewritten = rewrite_compact_date_predicates(sql, detected)
    assert rewritten == "SELECT * FROM logs WHERE day >= '20230601'"


def test_rewrite_yyyy_format_skips_iso_predicates():
    # A pure YYYY column has no month/day. ISO-date BETWEEN/compare rewrites
    # must be skipped (they'd produce nonsensical 6/8-char literals).
    samples = {"t.yr": ["2010", "2011", "2012"]}
    detected = detect_compact_date_columns(samples)
    sql = "SELECT * FROM t WHERE yr BETWEEN '2011-01-01' AND '2011-12-31'"
    rewritten = rewrite_compact_date_predicates(sql, detected)
    assert rewritten == sql


def test_rewrite_accepts_mapping_and_iterable_back_compat():
    # Iterable form (back-compat) must still work and assume YYYYMM.
    sql = "SELECT * FROM events WHERE strftime('%m', period) = '03'"
    via_list = rewrite_compact_date_predicates(sql, ["events.period"])
    via_map = rewrite_compact_date_predicates(sql, {"events.period": "YYYYMM"})
    assert via_list == via_map
    assert via_list == "SELECT * FROM events WHERE SUBSTR(period, 5, 2) = '03'"
