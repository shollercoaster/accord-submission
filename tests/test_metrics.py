import sqlite3

from nl2sql.contracts import Candidate, Decision, Solution, Spec
from nl2sql.eval.metrics import (
    execution_match,
    r_ves,
    repair_engagement_rate,
    repair_preservation_rate,
    repair_summary,
    soft_f1,
    usage_summary,
)
from nl2sql.usage import UsageTracker


def test_execution_match(sample_db):
    sql = "SELECT name FROM items"
    assert execution_match(sample_db, sql, sql, "sqlite") is True


def test_soft_f1():
    pred = [["a", "1"], ["b", "2"]]
    gold = [["a", "1"], ["b", "2"]]
    assert soft_f1(pred, gold) == 1.0


def test_r_ves(sample_db):
    sql = "SELECT name FROM items"
    score = r_ves(sample_db, sql, sql, iterate_num=1, dialect="sqlite")
    assert score >= 0.0


def test_r_ves_mismatch(sample_db):
    pred = "SELECT name FROM items"
    gold = "SELECT value FROM items"
    score = r_ves(sample_db, pred, gold, iterate_num=1, dialect="sqlite")
    assert score == 0.0


def test_execution_match_respects_duplicates(tmp_path):
    path = tmp_path / "dup.sqlite"
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("CREATE TABLE items (name TEXT)")
    cur.execute("INSERT INTO items (name) VALUES ('alpha')")
    cur.execute("INSERT INTO items (name) VALUES ('alpha')")
    conn.commit()
    conn.close()
    pred = "SELECT name FROM items"
    gold = "SELECT DISTINCT name FROM items"
    assert execution_match(str(path), pred, gold, "sqlite") is False


def _make_solution(task_id: str, log: list[str]) -> Solution:
    candidate = Candidate(candidate_id="c1", sql="SELECT 1")
    decision = Decision(final_candidate_id="c1", confidence=1.0, stop_reason="ok")
    return Solution(task_id=task_id, candidate=candidate, decision=decision, interaction_log=log)


def test_repair_engagement_rate_no_engagement():
    # When repair never fires, engagement is 0 and preservation is 0 (treat as N/A).
    solutions = [_make_solution("a", []), _make_solution("b", [])]
    assert repair_engagement_rate(solutions) == 0.0
    assert repair_preservation_rate(solutions) == 0.0
    summary = repair_summary(solutions)
    assert summary["repair_engagement_rate"] == 0.0
    assert summary["repair_engaged_count"] == 0
    assert summary["repair_preservation_rate"] == 0.0


def test_repair_engagement_rate_mixed():
    solutions = [
        _make_solution("a", ["repair_preserved_accord"]),
        _make_solution("b", ["repair_revised_accord"]),
        _make_solution("c", []),  # repair never fired
        _make_solution("d", ["repair_preserved_accord"]),
    ]
    summary = repair_summary(solutions)
    assert summary["repair_engagement_rate"] == 0.75  # 3 of 4 tasks engaged
    assert summary["repair_engaged_count"] == 3
    assert summary["repair_preserved_count"] == 2
    assert summary["repair_revised_count"] == 1
    assert summary["repair_preservation_rate"] == 2 / 3


def test_repair_summary_distinguishes_no_engagement_from_all_revised():
    # Same `repair_preservation_rate` (0.0) but very different stories.
    no_engage = [_make_solution("a", []), _make_solution("b", [])]
    all_revised = [
        _make_solution("a", ["repair_revised_accord"]),
        _make_solution("b", ["repair_revised_accord"]),
    ]
    s1 = repair_summary(no_engage)
    s2 = repair_summary(all_revised)
    assert s1["repair_preservation_rate"] == 0.0
    assert s2["repair_preservation_rate"] == 0.0
    assert s1["repair_engagement_rate"] == 0.0
    assert s2["repair_engagement_rate"] == 1.0


def test_usage_summary_sums_total_cost():
    # Real bug: avg_cost_usd was 0.0 because pricing was 0 per-1k. With non-zero
    # pricing, usage_summary must sum total_cost_usd across trackers and divide by N.
    t1 = UsageTracker(cost_cap_usd=10.0, wall_time_cap_s=60)
    t1.record_tokens(1000, 500, 0.0025, 0.01)  # $0.0025 + $0.005 = $0.0075
    t2 = UsageTracker(cost_cap_usd=10.0, wall_time_cap_s=60)
    t2.record_tokens(2000, 1000, 0.0025, 0.01)  # $0.005 + $0.01 = $0.015
    summary = usage_summary([t1, t2])
    expected_avg = (0.0075 + 0.015) / 2
    assert abs(summary["avg_cost_usd"] - expected_avg) < 1e-9
    assert summary["avg_input_tokens"] == 1500
    assert summary["avg_output_tokens"] == 750
