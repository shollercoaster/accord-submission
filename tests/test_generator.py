from unittest.mock import MagicMock

from nl2sql.agents.generator import generate_candidates
from nl2sql.config import Config
from nl2sql.contracts import CTESpec, Evidence, FilterSpec, PivotSpec, Plan, SelectExpr, Spec


def _orders_spec() -> Spec:
    return Spec(
        select=[SelectExpr(column="orders.customer_id")],
        from_tables=["orders"],
        where=[FilterSpec(column="orders.status", op="=", value="paid")],
        limit=5,
    )


def _orders_evidence() -> Evidence:
    return Evidence(
        tables=["orders"],
        columns=["orders.customer_id", "orders.status"],
    )


def test_candidate_ids_remain_unique_with_diversity_and_llm() -> None:
    llm = MagicMock()
    llm.complete_json.return_value = {
        "sql": "SELECT customer_id FROM orders WHERE status = 'paid' LIMIT 5"
    }

    candidates = generate_candidates(
        _orders_spec(),
        Plan(steps=["x"]),
        _orders_evidence(),
        Config(max_candidates=4),
        llm=llm,
        dialect="sqlite",
    )

    candidate_ids = [candidate.candidate_id for candidate in candidates]
    assert len(candidate_ids) == len(set(candidate_ids))


def test_diversity_generation_does_not_fabricate_name_columns() -> None:
    llm = MagicMock()
    llm.complete_json.return_value = {
        "sql": "SELECT customer_id FROM orders WHERE status = 'paid' LIMIT 5"
    }

    candidates = generate_candidates(
        _orders_spec(),
        Plan(steps=["x"]),
        _orders_evidence(),
        Config(max_candidates=4),
        llm=llm,
        dialect="sqlite",
    )

    assert all("orders.Name" not in candidate.sql for candidate in candidates)


def test_diversity_generation_adds_display_name_variant_when_available() -> None:
    llm = MagicMock()
    llm.complete_json.return_value = {
        "sql": "SELECT customer_id FROM orders LIMIT 5"
    }

    spec = Spec(
        select=[SelectExpr(column="orders.customer_id")],
        from_tables=["orders"],
        limit=5,
    )
    evidence = Evidence(
        tables=["orders"],
        columns=["orders.customer_id", "orders.name", "orders.status"],
    )

    candidates = generate_candidates(
        spec,
        Plan(steps=["x"]),
        evidence,
        Config(max_candidates=4),
        llm=llm,
        dialect="sqlite",
    )

    assert any("orders.name" in candidate.sql.lower() for candidate in candidates)


def test_recursive_cte_contract_renders_with_recursive_keyword() -> None:
    spec = Spec(
        select=[SelectExpr(column="seq.n")],
        from_tables=["seq"],
        ctes=[
            CTESpec(
                name="seq",
                raw_sql="SELECT 1 AS n UNION ALL SELECT n + 1 FROM seq WHERE n < 3",
                recursive=True,
            )
        ],
    )

    candidates = generate_candidates(
        spec,
        Plan(steps=["cte"]),
        Evidence(tables=[], columns=[]),
        Config(max_candidates=1),
        llm=None,
        dialect="sqlite",
    )

    assert candidates[0].sql.startswith("WITH RECURSIVE seq AS (")


def test_generator_rewrites_compact_date_predicates_for_yyyymm_columns() -> None:
    """LLM-emitted strftime/ISO predicates must be rewritten when the
    grounded ``Evidence`` flags the column as YYYYMM."""
    llm = MagicMock()
    llm.complete_json.return_value = {
        "sql": "SELECT * FROM yearmonth WHERE strftime('%Y', Date) = '2012'"
    }

    spec = Spec(
        select=[SelectExpr(column="yearmonth.Date")],
        from_tables=["yearmonth"],
    )
    evidence = Evidence(
        tables=["yearmonth"],
        columns=["yearmonth.Date"],
        column_samples={"yearmonth.Date": ["201201", "201202", "201312"]},
    )

    candidates = generate_candidates(
        spec,
        Plan(steps=["x"]),
        evidence,
        Config(max_candidates=2),
        llm=llm,
        dialect="sqlite",
    )

    # At least one LLM-derived candidate must carry the rewritten predicate.
    rewritten_sqls = [c.sql for c in candidates if "SUBSTR(Date, 1, 4)" in c.sql]
    assert rewritten_sqls, f"no compact-date rewrite applied; got: {[c.sql for c in candidates]}"
    assert all("strftime" not in c.sql for c in candidates)


def test_pivot_contract_renders_conditional_aggregates() -> None:
    spec = Spec(
        select=[SelectExpr(column="sales.region")],
        from_tables=["sales"],
        group_by=["sales.region"],
        pivot=PivotSpec(
            value_column="sales.amount",
            pivot_column="sales.quarter",
            pivot_values=["Q1", "Q2"],
            agg_function="SUM",
        ),
    )

    candidates = generate_candidates(
        spec,
        Plan(steps=["pivot"]),
        Evidence(tables=["sales"], columns=["sales.region", "sales.quarter", "sales.amount"]),
        Config(max_candidates=1),
        llm=None,
        dialect="sqlite",
    )

    sql = candidates[0].sql
    assert "CASE WHEN sales.quarter = 'Q1' THEN sales.amount END" in sql
    assert "CASE WHEN sales.quarter = 'Q2' THEN sales.amount END" in sql
    assert "AS Q1" in sql
    assert "AS Q2" in sql
