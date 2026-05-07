"""Tests for repair agent."""

from unittest.mock import MagicMock

from nl2sql.agents.repair import repair_candidate
from nl2sql.contracts import Candidate, Evidence, FilterSpec, OrderSpec, Plan, RepairResult, Spec, SelectExpr


class TestRepairCandidate:
    def test_no_llm_returns_same_candidate(self):
        """Without LLM, repair should return the original candidate."""
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["users"],
        )
        plan = Plan(steps=["step1"])
        evidence = Evidence(tables=["users"], columns=["id", "name"])
        candidate = Candidate(candidate_id="c1", sql="SELECT * FROM users")

        result = repair_candidate(spec, plan, evidence, candidate, llm=None)

        assert isinstance(result, RepairResult)
        assert result.candidate == candidate
        assert result.revised_spec is None

    def test_with_llm_returns_repaired(self):
        """With LLM, repair should return repaired SQL."""
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["users"],
        )
        plan = Plan(steps=["step1"])
        evidence = Evidence(tables=["users"], columns=["id", "name"])
        candidate = Candidate(candidate_id="c1", sql="SELECT * FROM uzers")  # typo

        # Mock LLM
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {"sql": "SELECT * FROM users"}

        result = repair_candidate(spec, plan, evidence, candidate, llm=mock_llm)

        assert result.candidate.sql == "SELECT * FROM users"
        assert result.candidate.candidate_id == "c1"
        assert result.revised_spec is None
        mock_llm.complete_json.assert_called_once()

    def test_llm_error_returns_original(self):
        """If LLM throws, should return original candidate."""
        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["users"],
        )
        plan = Plan(steps=["step1"])
        evidence = Evidence(tables=["users"], columns=["id", "name"])
        candidate = Candidate(candidate_id="c1", sql="SELECT * FROM uzers")

        # Mock LLM that throws
        mock_llm = MagicMock()
        mock_llm.complete_json.side_effect = Exception("API error")

        result = repair_candidate(spec, plan, evidence, candidate, llm=mock_llm)

        assert result.candidate == candidate
        assert result.revised_spec is None

    def test_with_registry(self):
        """Test repair with model registry."""
        from nl2sql.model_registry import ModelRegistry, ModelProvider, ModelCapabilities, CHAT_FORMAT

        spec = Spec(
            select=[SelectExpr(column="*")],
            from_tables=["users"],
        )
        plan = Plan(steps=["step1"])
        evidence = Evidence(tables=["users"], columns=["id", "name"])
        candidate = Candidate(candidate_id="c1", sql="SELECT * FROM uzers")

        # Create mock provider
        def mock_complete(prompt):
            return '{"sql": "SELECT * FROM users"}'

        provider = ModelProvider(
            model_id="test",
            complete_fn=mock_complete,
            capabilities=ModelCapabilities(json_mode=True),
            prompt_format=CHAT_FORMAT,
        )

        registry = ModelRegistry(default=provider)

        result = repair_candidate(spec, plan, evidence, candidate, registry=registry)

        assert "FROM users" in result.candidate.sql

    def test_preserves_candidate_id(self):
        """Repair should preserve the candidate ID."""
        spec = Spec(from_tables=["t"])
        plan = Plan()
        evidence = Evidence(tables=["t"])
        candidate = Candidate(candidate_id="unique_id_123", sql="SELECT 1")

        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {"sql": "SELECT 2"}

        result = repair_candidate(spec, plan, evidence, candidate, llm=mock_llm)

        assert result.candidate.candidate_id == "unique_id_123"

    def test_normalizes_sql(self):
        """Repaired SQL should be normalized."""
        spec = Spec(from_tables=["users"])
        plan = Plan()
        evidence = Evidence(tables=["users"])
        candidate = Candidate(candidate_id="c1", sql="SELECT * FROM users")

        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {"sql": "  SELECT   *   FROM   users  "}

        result = repair_candidate(spec, plan, evidence, candidate, llm=mock_llm)

        # Should be normalized (extra whitespace removed)
        assert "   " not in result.candidate.sql

    def test_intent_issue_does_not_weaken_spec(self):
        """Intent issues should not replace the active spec with a stripped skeleton."""
        spec = Spec(
            select=[SelectExpr(column="orders.customer_id"), SelectExpr(column="orders.amount", aggregation="SUM")],
            from_tables=["orders"],
            where=[FilterSpec(column="orders.status", op="=", value="paid")],
            group_by=["orders.customer_id"],
            order_by=[OrderSpec(column="orders.created_at", direction="DESC")],
            limit=5,
            intent_summary="total orders per customer",
        )
        plan = Plan()
        evidence = Evidence(tables=["orders"], columns=["id", "customer_id", "amount"])
        candidate = Candidate(candidate_id="c1", sql="SELECT * FROM orders")

        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "sql": "SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id",
            "intent_issue": "missing GROUP BY for per-customer aggregation",
        }

        result = repair_candidate(spec, plan, evidence, candidate, llm=mock_llm)

        assert result.revised_spec is None
        assert result.candidate.sql == "SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id"
        assert result.intent_issue == "missing GROUP BY for per-customer aggregation"
