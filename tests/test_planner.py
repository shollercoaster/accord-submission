from nl2sql.agents.planner import plan_sql
from nl2sql.contracts import Evidence, OrderSpec, SelectExpr, Spec


def test_plan_sql_includes_offset_without_llm() -> None:
    spec = Spec(
        select=[SelectExpr(column="employees.name")],
        from_tables=["employees"],
        order_by=[OrderSpec(column="employees.salary", direction="DESC")],
        limit=1,
        offset=2,
    )

    plan = plan_sql(spec, Evidence(tables=["employees"], columns=["employees.name"]))

    assert "LIMIT 1" in plan.steps
    assert "OFFSET 2" in plan.steps
