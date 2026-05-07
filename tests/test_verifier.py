from nl2sql.agents.verifier import verify_candidate
from nl2sql.contracts import Candidate, ExecResult, OrderSpec, SelectExpr, Spec


def test_verifier_requires_offset_when_spec_demands_it() -> None:
    spec = Spec(
        select=[SelectExpr(column="employees.name")],
        from_tables=["employees"],
        order_by=[OrderSpec(column="employees.salary", direction="DESC")],
        limit=1,
        offset=2,
        intent_summary="3rd highest salary",
    )
    candidate = Candidate(
        candidate_id="c1",
        sql="SELECT employees.name FROM employees ORDER BY employees.salary DESC LIMIT 1",
    )
    exec_result = ExecResult(status="ok", columns=["name"], sample_rows=[["Alice"]])

    report = verify_candidate(spec, candidate, exec_result)

    assert any("offset" in issue for issue in report.issues)
    assert report.alignment_score < 1.0
