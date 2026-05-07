"""Tests for the ranking/window agent."""

from unittest.mock import MagicMock

from nl2sql.agents.generator import generate_candidates
from nl2sql.agents.ranking import build_ranking_spec
from nl2sql.config import Config
from nl2sql.contracts import Evidence, Task
from nl2sql.schema_types import SchemaGraph, Table, ForeignKey


def _make_schema():
    return SchemaGraph(
        tables={
            "employees": Table(name="employees", columns=["id", "name", "salary", "dept_id"]),
            "departments": Table(name="departments", columns=["id", "name"]),
        },
        foreign_keys=[
            ForeignKey(from_table="employees", from_columns=("dept_id",), to_table="departments", to_columns=("id",)),
        ],
    )


def _make_evidence():
    return Evidence(
        tables=["employees", "departments"],
        columns=["employees.id", "employees.name", "employees.salary", "employees.dept_id",
                 "departments.id", "departments.name"],
    )


class TestTopNSimple:
    def test_top_n_simple_strategy(self):
        """top_n_simple strategy should produce ORDER BY + LIMIT."""
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "strategy": "top_n_simple",
            "select_columns": ["employees.name", "employees.salary"],
            "from_table": "employees",
            "joins": [],
            "partition_columns": [],
            "order_columns": ["employees.salary"],
            "order_direction": "DESC",
            "n_value": 5,
            "where_filters": [],
            "reasoning": "Top 5 highest paid employees",
        }
        task = Task(task_id="1", question="top 5 highest paid employees", db_id="test", dialect="sqlite")
        spec = build_ranking_spec(task, _make_evidence(), _make_schema(), llm=mock_llm)
        assert spec.limit == 5
        assert len(spec.order_by) == 1
        assert spec.order_by[0].direction == "DESC"


class TestTopNPerGroup:
    def test_top_n_per_group_creates_cte(self):
        """top_n_per_group should create a CTE with ROW_NUMBER."""
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "strategy": "top_n_per_group",
            "select_columns": ["employees.name", "employees.salary"],
            "from_table": "employees",
            "joins": [],
            "partition_columns": ["employees.dept_id"],
            "order_columns": ["employees.salary"],
            "order_direction": "DESC",
            "n_value": 1,
            "where_filters": [],
            "reasoning": "Highest paid per department",
        }
        task = Task(task_id="1", question="highest paid employee per department", db_id="test", dialect="sqlite")
        spec = build_ranking_spec(task, _make_evidence(), _make_schema(), llm=mock_llm)
        assert len(spec.ctes) == 1
        assert "ROW_NUMBER" in spec.ctes[0].raw_sql
        assert "ranked" in spec.from_tables

    def test_top_n_per_group_generates_executable_sql(self):
        """Generated SQL should include the WITH clause for the ranking CTE."""
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "strategy": "top_n_per_group",
            "select_columns": ["employees.name", "employees.salary"],
            "from_table": "employees",
            "joins": [],
            "partition_columns": ["employees.dept_id"],
            "order_columns": ["employees.salary"],
            "order_direction": "DESC",
            "n_value": 1,
            "where_filters": [],
            "reasoning": "Highest paid per department",
        }
        task = Task(task_id="1", question="highest paid employee per department", db_id="test", dialect="sqlite")
        spec = build_ranking_spec(task, _make_evidence(), _make_schema(), llm=mock_llm)

        candidates = generate_candidates(spec, plan=type("Plan", (), {"steps": ["rank"]})(), evidence=_make_evidence(), cfg=Config(max_candidates=1), llm=None, dialect="sqlite")

        assert candidates[0].sql.startswith("WITH ranked AS (")
        assert "ROW_NUMBER()" in candidates[0].sql
        assert "WHERE rn <= 1" in candidates[0].sql
        assert "FROM employees) SELECT employees.name" not in candidates[0].sql
        assert "FROM employees) SELECT name, salary FROM ranked" in candidates[0].sql

    def test_top_n_per_group_diversity_candidates_keep_ctes(self):
        """Spec-derived ranking variants must retain the CTE definition."""
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "strategy": "top_n_per_group",
            "select_columns": ["employees.name", "employees.salary"],
            "from_table": "employees",
            "joins": [],
            "partition_columns": ["employees.dept_id"],
            "order_columns": ["employees.salary"],
            "order_direction": "DESC",
            "n_value": 1,
            "where_filters": [],
            "reasoning": "Highest paid per department",
        }
        task = Task(task_id="1", question="highest paid employee per department", db_id="test", dialect="sqlite")
        spec = build_ranking_spec(task, _make_evidence(), _make_schema(), llm=mock_llm)

        llm = MagicMock()
        llm.complete_json.return_value = {"sql": "SELECT name, salary FROM ranked WHERE rn <= 1"}
        candidates = generate_candidates(
            spec,
            plan=type("Plan", (), {"steps": ["rank"]})(),
            evidence=_make_evidence(),
            cfg=Config(max_candidates=2),
            llm=llm,
            dialect="sqlite",
        )

        spec_to_sql_candidates = [candidate for candidate in candidates if candidate.plan.startswith("spec-to-sql")]
        assert spec_to_sql_candidates
        assert all(candidate.sql.startswith("WITH ranked AS (") for candidate in spec_to_sql_candidates)


class TestNthValue:
    def test_nth_value_uses_offset(self):
        """nth_value strategy should use ORDER BY + LIMIT/OFFSET."""
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "strategy": "nth_value",
            "select_columns": ["employees.name", "employees.salary"],
            "from_table": "employees",
            "joins": [],
            "partition_columns": [],
            "order_columns": ["employees.salary"],
            "order_direction": "DESC",
            "n_value": 2,
            "where_filters": [],
            "reasoning": "2nd highest salary",
        }
        task = Task(task_id="1", question="2nd highest salary", db_id="test", dialect="sqlite")
        spec = build_ranking_spec(task, _make_evidence(), _make_schema(), llm=mock_llm)
        assert spec.offset == 1

        candidates = generate_candidates(spec, plan=type("Plan", (), {"steps": ["rank"]})(), evidence=_make_evidence(), cfg=Config(max_candidates=1), llm=None, dialect="sqlite")

        assert "LIMIT 1 OFFSET 1" in candidates[0].sql


class TestRankingPrompt:
    def test_prompt_includes_cte_context(self):
        """LLM ranking prompts should include CTE details for downstream generation."""
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "strategy": "top_n_per_group",
            "select_columns": ["employees.name", "employees.salary"],
            "from_table": "employees",
            "joins": [],
            "partition_columns": ["employees.dept_id"],
            "order_columns": ["employees.salary"],
            "order_direction": "DESC",
            "n_value": 1,
            "where_filters": [],
            "reasoning": "Highest paid per department",
        }
        task = Task(task_id="1", question="highest paid employee per department", db_id="test", dialect="sqlite")
        spec = build_ranking_spec(task, _make_evidence(), _make_schema(), llm=mock_llm)

        llm = MagicMock()
        llm.complete_json.return_value = {"sql": "SELECT 1"}
        generate_candidates(spec, plan=type("Plan", (), {"steps": ["rank"]})(), evidence=_make_evidence(), cfg=Config(max_candidates=2), llm=llm, dialect="sqlite")

        prompt = llm.complete_json.call_args[0][0]
        assert "CTEs:" in prompt
        assert "ranked" in prompt
        assert "ROW_NUMBER()" in prompt

    def test_prompt_includes_offset_context(self):
        """Nth-value prompts should preserve OFFSET semantics for LLM candidates."""
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "strategy": "nth_value",
            "select_columns": ["employees.name", "employees.salary"],
            "from_table": "employees",
            "joins": [],
            "partition_columns": [],
            "order_columns": ["employees.salary"],
            "order_direction": "DESC",
            "n_value": 3,
            "where_filters": [],
            "reasoning": "3rd highest salary",
        }
        task = Task(task_id="1", question="3rd highest salary", db_id="test", dialect="sqlite")
        spec = build_ranking_spec(task, _make_evidence(), _make_schema(), llm=mock_llm)

        llm = MagicMock()
        llm.complete_json.return_value = {"sql": "SELECT 1"}
        generate_candidates(
            spec,
            plan=type("Plan", (), {"steps": ["rank"]})(),
            evidence=_make_evidence(),
            cfg=Config(max_candidates=2),
            llm=llm,
            dialect="sqlite",
        )

        prompt = llm.complete_json.call_args[0][0]
        assert "OFFSET: 2" in prompt


class TestNoLLM:
    def test_no_llm_raises(self):
        """Without LLM, should raise RuntimeError."""
        import pytest
        task = Task(task_id="1", question="top 5", db_id="test", dialect="sqlite")
        with pytest.raises(RuntimeError, match="requires an LLM"):
            build_ranking_spec(task, _make_evidence(), _make_schema())
