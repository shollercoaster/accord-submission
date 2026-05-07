from nl2sql.agents.anti_join import _ANTI_JOIN_PROMPT
from nl2sql.agents.generator import _apply_sql_fixes
from nl2sql.agents.set_ops import _SET_OPS_PROMPT
from nl2sql.agents.spec import _SPEC_PROMPT
from nl2sql.contracts import Candidate, SelectExpr, Spec
from nl2sql.cte_planner import _DIRECT_CTE_PROMPT, _fix_common_sql_issues


BANNED_WORKLOAD_TOKENS = [
    "has_pet",
    "students_with_dogs",
    "concert_singer",
    "car_makers",
    "spider 2.0",
    "bird mini-dev",
    "customer_unique_id (not customer_id)",
    "yash chopra",
]


def test_core_prompts_are_workload_agnostic() -> None:
    prompt_blob = "\n".join(
        [_SPEC_PROMPT, _DIRECT_CTE_PROMPT, _ANTI_JOIN_PROMPT, _SET_OPS_PROMPT]
    ).lower()
    for token in BANNED_WORKLOAD_TOKENS:
        assert token not in prompt_blob


def test_cte_common_fixes_do_not_apply_dataset_rewrites() -> None:
    sql = (
        "SELECT * FROM car_makers "
        "JOIN model_list ON car_makers.Maker = model_list.Maker "
        "WHERE PetType = 'Cat'"
    )
    fixed = _fix_common_sql_issues(sql, dialect="")
    assert "car_makers.Maker = model_list.Maker" in fixed
    assert "PetType = 'Cat'" in fixed


def test_generator_fixes_do_not_force_domain_specific_column_swaps() -> None:
    spec = Spec(select=[SelectExpr(column="stadium.Name")], from_tables=["concert"])
    candidates = [
        Candidate(
            candidate_id="c1",
            sql=(
                "SELECT stadium.Name FROM concert "
                "JOIN stadium ON concert.Stadium_ID = stadium.Stadium_ID "
                "GROUP BY stadium.Name"
            ),
        )
    ]

    fixed = _apply_sql_fixes(
        candidates=candidates,
        spec=spec,
        question="What is the year of each concert?",
        dialect="sqlite",
    )
    assert len(fixed) == 1
    assert "concert.Year" not in fixed[0].sql
    assert "stadium.Name" in fixed[0].sql
