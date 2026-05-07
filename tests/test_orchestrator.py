from nl2sql.config import Config
from nl2sql.contracts import CTESpec, Candidate, Evidence, ExecResult, Plan, RepairResult, SelectExpr, Spec, Task, VerifierReport
import nl2sql.orchestrator as orchestrator_module
from nl2sql.orchestrator import orchestrate, DIRECT_GENERATION_PLAN_TAG, NO_SQL_PLAN_TAG
from nl2sql.agents.spec import SpecAlignmentError


def test_orchestrate_heuristic(sample_db):
    task = Task(
        task_id="1",
        question="list items",
        db_id="sample",
        dialect="sqlite",
        db_path=sample_db,
    )
    cfg = Config(max_candidates=1, max_rounds=1, sample_limit=5)
    solution = orchestrate(task, cfg)
    assert solution.candidate.exec_result is not None
    assert solution.candidate.exec_result.status == "ok"


def test_orchestrate_skips_execution_for_unconfigured_dialect():
    task = Task(
        task_id="1",
        question="list items",
        db_id="sample",
        dialect="bigquery",
        db_path=None,
    )
    cfg = Config(max_candidates=1, max_rounds=1, sample_limit=5)
    schema_text = "items:\n  Columns: id, name\n"
    solution = orchestrate(task, cfg, schema_text=schema_text)
    assert solution.candidate.exec_result is not None
    assert "execution skipped" in (solution.candidate.exec_result.error or "")


def test_orchestrate_rebuilds_accord_when_repair_flags_intent_issue(monkeypatch, sample_db):
    task = Task(
        task_id="1",
        question="list item names",
        db_id="sample",
        dialect="sqlite",
        db_path=sample_db,
    )
    cfg = Config(max_candidates=1, max_rounds=1, max_repair_rounds=1, sample_limit=5)
    evidence = Evidence(tables=["items"], columns=["items.id", "items.name"])
    initial_spec = Spec(
        select=[SelectExpr(column="items.id")],
        from_tables=["items"],
        intent_summary="initial accord",
    )
    revised_spec = Spec(
        select=[SelectExpr(column="items.name")],
        from_tables=["items"],
        intent_summary="revised accord",
    )
    build_feedback = []

    def fake_ground_schema(*args, **kwargs):
        return evidence

    def fake_build_spec(task_obj, *args, **kwargs):
        build_feedback.append((task_obj.meta or {}).get("repair_feedback"))
        if (task_obj.meta or {}).get("repair_feedback"):
            return revised_spec
        return initial_spec

    def fake_plan_sql(spec, evidence, **kwargs):
        return Plan(steps=[f"PLAN {spec.intent_summary}"])

    def fake_generate_candidates(spec, *args, **kwargs):
        if spec.intent_summary == "revised accord":
            return [Candidate(candidate_id="c1", sql="SELECT name FROM items")]
        return [Candidate(candidate_id="c1", sql="SELECT missing_column FROM items")]

    def fake_run_sql(db_path, sql, **kwargs):
        if sql == "SELECT name FROM items":
            return ExecResult(status="ok", row_count=1, columns=["name"], sample_rows=[["alpha"]])
        return ExecResult(status="error", error="no such column: missing_column")

    def fake_verify(spec, candidate, exec_result, **kwargs):
        if spec.intent_summary == "revised accord":
            return VerifierReport(alignment_score=0.9, issues=[])
        return VerifierReport(alignment_score=0.2, issues=[exec_result.error or "error"])

    def fake_repair(*args, **kwargs):
        candidate = args[3]
        return RepairResult(
            candidate=Candidate(candidate_id=candidate.candidate_id, sql="SELECT placeholder FROM items"),
            intent_issue="selected id column instead of display name",
        )

    monkeypatch.setattr(orchestrator_module, "ground_schema", fake_ground_schema)
    monkeypatch.setattr(orchestrator_module, "build_spec", fake_build_spec)
    monkeypatch.setattr(orchestrator_module, "plan_sql", fake_plan_sql)
    monkeypatch.setattr(orchestrator_module, "generate_candidates", fake_generate_candidates)
    monkeypatch.setattr(orchestrator_module, "run_sql", fake_run_sql)
    monkeypatch.setattr(orchestrator_module, "verify_candidate", fake_verify)
    monkeypatch.setattr(orchestrator_module, "repair_candidate", fake_repair)

    solution = orchestrate(task, cfg)

    assert solution.candidate.sql == "SELECT name FROM items"
    assert build_feedback == [None, "selected id column instead of display name"]


def test_orchestrate_expands_candidate_budget_in_second_round(monkeypatch, sample_db):
    task = Task(
        task_id="1",
        question="list items",
        db_id="sample",
        dialect="sqlite",
        db_path=sample_db,
    )
    cfg = Config(
        max_candidates=24,
        initial_candidates=8,
        max_rounds=2,
        adaptive_sampling=True,
        sample_limit=5,
        max_repair_rounds=0,
    )

    observed_budgets = []
    spec = Spec(
        select=[SelectExpr(column="items.name")],
        from_tables=["items"],
        intent_summary="items",
    )
    evidence = Evidence(tables=["items"], columns=["items.id", "items.name"])

    def fake_ground_schema(*args, **kwargs):
        return evidence

    def fake_build_spec(*args, **kwargs):
        return spec

    def fake_plan_sql(*args, **kwargs):
        return Plan(steps=["items"])

    def fake_generate_candidates(_spec, _plan, _evidence, cfg_obj, **kwargs):
        observed_budgets.append(cfg_obj.max_candidates)
        if cfg_obj.max_candidates == 8:
            return [
                Candidate(candidate_id="c1", sql="SELECT name FROM items WHERE id = 1"),
                Candidate(candidate_id="c2", sql="SELECT name FROM items WHERE id = 2"),
            ]
        return [
            Candidate(candidate_id="c1", sql="SELECT name FROM items ORDER BY id"),
            Candidate(candidate_id="c2", sql="SELECT name FROM items ORDER BY id"),
            Candidate(candidate_id="c3", sql="SELECT name FROM items ORDER BY id"),
        ]

    def fake_run_sql(db_path, sql, **kwargs):
        if "ORDER BY id" in sql:
            return ExecResult(status="ok", row_count=2, columns=["name"], sample_rows=[["alpha"], ["beta"]])
        if "id = 1" in sql:
            return ExecResult(status="ok", row_count=1, columns=["name"], sample_rows=[["alpha"]])
        return ExecResult(status="ok", row_count=1, columns=["name"], sample_rows=[["beta"]])

    def fake_verify(*args, **kwargs):
        return VerifierReport(alignment_score=0.9, issues=[])

    monkeypatch.setattr(orchestrator_module, "ground_schema", fake_ground_schema)
    monkeypatch.setattr(orchestrator_module, "build_spec", fake_build_spec)
    monkeypatch.setattr(orchestrator_module, "plan_sql", fake_plan_sql)
    monkeypatch.setattr(orchestrator_module, "generate_candidates", fake_generate_candidates)
    monkeypatch.setattr(orchestrator_module, "run_sql", fake_run_sql)
    monkeypatch.setattr(orchestrator_module, "verify_candidate", fake_verify)

    solution = orchestrate(task, cfg)

    assert observed_budgets == [8, 24]
    assert solution.candidate.sql == "SELECT name FROM items ORDER BY id"


def test_orchestrate_routes_to_direct_fallback_on_spec_alignment_error(monkeypatch, sample_db):
    """When the spec/accord builder cannot align with the schema, the
    orchestrator must NOT emit a heuristic SELECT * placeholder. Instead it
    routes to direct LLM generation and tags the candidate accordingly."""
    task = Task(
        task_id="42",
        question="list items",
        db_id="sample",
        dialect="sqlite",
        db_path=sample_db,
    )
    cfg = Config(max_candidates=1, max_rounds=1, sample_limit=5)
    evidence = Evidence(tables=["items"], columns=["items.id", "items.name"])

    def fake_ground_schema(*args, **kwargs):
        return evidence

    def fake_build_spec(*args, **kwargs):
        raise SpecAlignmentError(
            "could not align with schema",
            attempts=3,
            last_error="Column 'phantom' not found in schema",
        )

    def fake_build_cte_accord(*args, **kwargs):
        return None  # force fall-through to standard build_spec

    captured: dict = {}

    def fake_direct_candidates(_task, _schema, _llm, _registry, num_candidates, column_samples=None):
        captured["num"] = num_candidates
        captured["column_samples"] = column_samples
        return [Candidate(candidate_id="c1", sql="SELECT name FROM items", plan=DIRECT_GENERATION_PLAN_TAG)]

    monkeypatch.setattr(orchestrator_module, "ground_schema", fake_ground_schema)
    monkeypatch.setattr(orchestrator_module, "build_spec", fake_build_spec)
    monkeypatch.setattr(
        orchestrator_module, "_generate_direct_fallback_candidates", fake_direct_candidates
    )
    import nl2sql.cte_planner as cte_planner_module
    monkeypatch.setattr(cte_planner_module, "build_cte_accord", fake_build_cte_accord)

    solution = orchestrate(task, cfg)

    assert solution.candidate.plan == DIRECT_GENERATION_PLAN_TAG
    assert solution.candidate.sql == "SELECT name FROM items"
    assert solution.decision.stop_reason == "direct_generation_fallback"
    # No phantom heuristic SQL leaked into the pool.
    assert "SELECT *" not in solution.candidate.sql
    # Spec is None because alignment failed.
    assert solution.spec is None
    assert captured["num"] == cfg.max_candidates


def test_orchestrate_direct_fallback_emits_no_sql_when_no_llm(monkeypatch, sample_db):
    """If the spec builder fails AND no LLM is reachable, the fallback must
    emit an empty-SQL candidate tagged ``no_sql`` rather than fabricating
    SELECT * garbage."""
    task = Task(
        task_id="43",
        question="list items",
        db_id="sample",
        dialect="sqlite",
        db_path=sample_db,
    )
    cfg = Config(max_candidates=1, max_rounds=1, sample_limit=5)
    evidence = Evidence(tables=["items"], columns=["items.id", "items.name"])

    def fake_ground_schema(*args, **kwargs):
        return evidence

    def fake_build_spec(*args, **kwargs):
        raise SpecAlignmentError("alignment failed", attempts=3, last_error=None)

    def fake_build_cte_accord(*args, **kwargs):
        return None

    monkeypatch.setattr(orchestrator_module, "ground_schema", fake_ground_schema)
    monkeypatch.setattr(orchestrator_module, "build_spec", fake_build_spec)
    import nl2sql.cte_planner as cte_planner_module
    monkeypatch.setattr(cte_planner_module, "build_cte_accord", fake_build_cte_accord)

    # Pass no llm/registry → direct fallback should produce no_sql placeholder.
    solution = orchestrate(task, cfg)

    assert solution.candidate.plan == NO_SQL_PLAN_TAG
    assert solution.candidate.sql == ""
    assert solution.candidate.score == 0.0
    assert solution.decision.stop_reason == "direct_generation_fallback"
    assert solution.decision.confidence == 0.0


def test_orchestrate_prefers_validated_cte_accord(monkeypatch, sample_db):
    task = Task(
        task_id="1",
        question="Which customers spent more than 100 total?",
        db_id="sample",
        dialect="sqlite",
        db_path=sample_db,
    )
    cfg = Config(max_candidates=1, max_rounds=1, sample_limit=5)
    evidence = Evidence(
        tables=["orders", "customers"],
        columns=["orders.customer_id", "orders.amount", "customers.id", "customers.name"],
    )
    cte_spec = Spec(
        select=[SelectExpr(column="customers.name")],
        from_tables=["customer_totals"],
        joins=[],
        where=[],
        ctes=[
            CTESpec(
                name="customer_totals",
                raw_sql="SELECT orders.customer_id AS customer_id, SUM(orders.amount) AS total_amount FROM orders GROUP BY orders.customer_id",
                columns=["customer_id", "total_amount"],
            )
        ],
        intent_summary="validated cte accord",
    )

    def fake_ground_schema(*args, **kwargs):
        return evidence

    def fail_build_spec(*args, **kwargs):
        raise AssertionError("standard spec builder should not run when a validated cte accord is available")

    def fake_plan_sql(spec, evidence, **kwargs):
        assert spec.intent_summary == "validated cte accord"
        return Plan(steps=["cte plan"])

    def fake_generate_candidates(spec, *args, **kwargs):
        assert spec.intent_summary == "validated cte accord"
        return [Candidate(candidate_id="c1", sql="WITH customer_totals AS (SELECT customer_id, SUM(amount) AS total_amount FROM orders GROUP BY customer_id) SELECT name FROM customers")]

    def fake_run_sql(db_path, sql, **kwargs):
        return ExecResult(status="ok", row_count=1, columns=["name"], sample_rows=[["alpha"]])

    def fake_verify(*args, **kwargs):
        return VerifierReport(alignment_score=0.9, issues=[])

    monkeypatch.setattr(orchestrator_module, "ground_schema", fake_ground_schema)
    monkeypatch.setattr(orchestrator_module, "build_spec", fail_build_spec)
    monkeypatch.setattr(orchestrator_module, "plan_sql", fake_plan_sql)
    monkeypatch.setattr(orchestrator_module, "generate_candidates", fake_generate_candidates)
    monkeypatch.setattr(orchestrator_module, "run_sql", fake_run_sql)
    monkeypatch.setattr(orchestrator_module, "verify_candidate", fake_verify)

    import nl2sql.cte_planner as cte_planner_module
    monkeypatch.setattr(cte_planner_module, "build_cte_accord", lambda *args, **kwargs: cte_spec)

    solution = orchestrate(task, cfg)

    assert solution.candidate.sql.startswith("WITH customer_totals AS")


# ---------------------------------------------------------------------------
# Repair-trigger condition tests
# ---------------------------------------------------------------------------


def _install_repair_test_env(
    monkeypatch,
    *,
    initial_sql: str,
    initial_exec: ExecResult,
    initial_alignment: float,
    repaired_sql: str = "SELECT name FROM items",
    repaired_exec: ExecResult | None = None,
    repaired_alignment: float = 0.95,
    spec: Spec | None = None,
):
    """Stub orchestrator dependencies for a deterministic single-round run.

    Returns a captured-call dict the test can introspect after orchestrate().
    """
    spec = spec or Spec(
        select=[SelectExpr(column="items.name")],
        from_tables=["items"],
        intent_summary="items",
    )
    evidence = Evidence(tables=["items"], columns=["items.id", "items.name"])
    captured: dict = {"repair_calls": []}

    def fake_ground_schema(*args, **kwargs):
        return evidence

    def fake_build_spec(*args, **kwargs):
        return spec

    def fake_plan_sql(*args, **kwargs):
        return Plan(steps=["items"])

    def fake_generate_candidates(*args, **kwargs):
        return [Candidate(candidate_id="c1", sql=initial_sql)]

    def fake_run_sql(db_path, sql, **kwargs):
        if sql == initial_sql:
            return initial_exec
        if repaired_exec is not None:
            return repaired_exec
        return ExecResult(status="ok", row_count=1, columns=["name"], sample_rows=[["alpha"]])

    def fake_verify(_spec, candidate, exec_result, **kwargs):
        if candidate.sql == initial_sql:
            return VerifierReport(
                alignment_score=initial_alignment,
                issues=["alignment_low"] if initial_alignment < 0.7 else [],
            )
        return VerifierReport(alignment_score=repaired_alignment, issues=[])

    def fake_repair(spec_arg, plan_arg, evidence_arg, candidate_arg, **kwargs):
        captured["repair_calls"].append({
            "candidate_sql": candidate_arg.sql,
            "error_message": kwargs.get("error_message", ""),
            "competing_sql": kwargs.get("competing_sql", ""),
        })
        return RepairResult(
            candidate=Candidate(candidate_id=candidate_arg.candidate_id, sql=repaired_sql),
        )

    import nl2sql.cte_planner as cte_planner_module
    monkeypatch.setattr(orchestrator_module, "ground_schema", fake_ground_schema)
    monkeypatch.setattr(orchestrator_module, "build_spec", fake_build_spec)
    monkeypatch.setattr(orchestrator_module, "plan_sql", fake_plan_sql)
    monkeypatch.setattr(orchestrator_module, "generate_candidates", fake_generate_candidates)
    monkeypatch.setattr(orchestrator_module, "run_sql", fake_run_sql)
    monkeypatch.setattr(orchestrator_module, "verify_candidate", fake_verify)
    monkeypatch.setattr(orchestrator_module, "repair_candidate", fake_repair)
    monkeypatch.setattr(cte_planner_module, "build_cte_accord", lambda *args, **kwargs: None)
    return captured


def test_repair_does_not_trigger_when_top_candidate_is_in_largest_cluster(
    monkeypatch, sample_db
):
    """Tightened gate: when the chosen candidate sits in the single largest
    fingerprint cluster, repair must NOT fire even if the verifier alignment
    is below threshold. This prevents repair from overwriting a likely-correct
    consensus answer with a worse one (the v6 regression that motivated this
    fix)."""
    task = Task(task_id="1", question="list", db_id="sample", dialect="sqlite", db_path=sample_db)
    cfg = Config(
        max_candidates=1,
        max_rounds=1,
        max_repair_rounds=1,
        sample_limit=5,
        repair_alignment_threshold=0.7,
    )
    # Single candidate → its cluster (size 1) is trivially the single largest
    # of the exec_ok pool (total 1). Minority gate fails, repair must NOT run.
    initial_exec = ExecResult(status="ok", row_count=1, columns=["id"], sample_rows=[["1"]])
    captured = _install_repair_test_env(
        monkeypatch,
        initial_sql="SELECT id FROM items",
        initial_exec=initial_exec,
        initial_alignment=0.5,
    )

    solution = orchestrate(task, cfg)

    assert "repair_triggered_low_alignment" not in solution.interaction_log
    assert "repair_triggered_exec_fail" not in solution.interaction_log
    assert captured["repair_calls"] == []
    # Original (low-alignment) candidate is preserved.
    assert solution.candidate.sql == "SELECT id FROM items"


def test_repair_triggers_when_minority_cluster_with_better_competitor(
    monkeypatch, sample_db
):
    """The low-alignment trigger fires only when the chosen candidate sits in
    a minority fingerprint cluster AND a competitor in another cluster has
    strictly higher alignment.

    Setup: 4 exec_ok candidates across 3 fingerprint clusters.
      cluster A: c1@0.6, c2@0.6  (size 2, picked by rank — largest)
      cluster B: c3@0.95          (size 1, but higher alignment)
      cluster C: c4@0.4           (size 1)
    Total = 4. Cluster A size 2 → 2*2 = 4, NOT < 4 → A is NOT minority.
    So the chosen candidate does not sit in a minority cluster → trigger
    must NOT fire under the tightened gate.
    """
    task = Task(task_id="1", question="list", db_id="sample", dialect="sqlite", db_path=sample_db)
    cfg = Config(
        max_candidates=4,
        max_rounds=1,
        max_repair_rounds=1,
        sample_limit=5,
        repair_alignment_threshold=0.7,
        adaptive_sampling=False,
    )
    spec = Spec(
        select=[SelectExpr(column="items.name")],
        from_tables=["items"],
        intent_summary="items",
    )
    evidence = Evidence(tables=["items"], columns=["items.id", "items.name"])

    cluster_a_exec = ExecResult(status="ok", row_count=1, columns=["id"], sample_rows=[["1"]])
    cluster_b_exec = ExecResult(status="ok", row_count=1, columns=["name"], sample_rows=[["alpha"]])
    cluster_c_exec = ExecResult(status="ok", row_count=1, columns=["both"], sample_rows=[["x"]])

    cands = [
        ("c1", "SELECT id FROM items WHERE id=1", cluster_a_exec, 0.6),
        ("c2", "SELECT id FROM items WHERE id=2", cluster_a_exec, 0.6),
        ("c3", "SELECT name FROM items", cluster_b_exec, 0.95),
        ("c4", "SELECT id, name FROM items", cluster_c_exec, 0.4),
    ]
    sql_to_exec = {sql: exec_r for _, sql, exec_r, _ in cands}
    sql_to_align = {sql: align for _, sql, _, align in cands}
    captured: dict = {"repair_calls": []}

    def fake_ground(*args, **kwargs):
        return evidence

    def fake_build(*args, **kwargs):
        return spec

    def fake_plan(*args, **kwargs):
        return Plan(steps=["items"])

    def fake_gen(*args, **kwargs):
        return [Candidate(candidate_id=cid, sql=sql) for cid, sql, _, _ in cands]

    def fake_exec(_db, sql, **kwargs):
        return sql_to_exec[sql]

    def fake_verify(_spec, candidate, exec_result, **kwargs):
        return VerifierReport(alignment_score=sql_to_align[candidate.sql], issues=[])

    def fake_repair(spec_arg, plan_arg, ev_arg, candidate_arg, **kwargs):
        captured["repair_calls"].append({
            "candidate_sql": candidate_arg.sql,
            "competing_sql": kwargs.get("competing_sql", ""),
        })
        return RepairResult(
            candidate=Candidate(candidate_id=candidate_arg.candidate_id, sql="SELECT name FROM items"),
        )

    import nl2sql.cte_planner as cte_planner_module
    monkeypatch.setattr(orchestrator_module, "ground_schema", fake_ground)
    monkeypatch.setattr(orchestrator_module, "build_spec", fake_build)
    monkeypatch.setattr(orchestrator_module, "plan_sql", fake_plan)
    monkeypatch.setattr(orchestrator_module, "generate_candidates", fake_gen)
    monkeypatch.setattr(orchestrator_module, "run_sql", fake_exec)
    monkeypatch.setattr(orchestrator_module, "verify_candidate", fake_verify)
    monkeypatch.setattr(orchestrator_module, "repair_candidate", fake_repair)
    monkeypatch.setattr(cte_planner_module, "build_cte_accord", lambda *a, **kw: None)

    solution = orchestrate(task, cfg)

    # Cluster A is the largest — chosen candidate is NOT in a minority
    # cluster, even though a competitor with higher alignment exists in
    # cluster B. Tightened gate must keep repair off.
    assert "repair_triggered_low_alignment" not in solution.interaction_log
    assert captured["repair_calls"] == []


def test_repair_safety_net_reverts_on_structural_trigger(monkeypatch, sample_db):
    """Structural-issues trigger requires ≥2 findings. When repair fires
    via that path but its output is not strictly better, the safety net
    reverts to the original and emits repair_reverted_no_improvement."""
    task = Task(task_id="1", question="list", db_id="sample", dialect="sqlite", db_path=sample_db)
    cfg = Config(
        max_candidates=1,
        max_rounds=1,
        max_repair_rounds=1,
        sample_limit=5,
        repair_alignment_threshold=0.7,
    )

    # Build a spec that demands a JOIN + GROUP BY + DISTINCT, so a candidate
    # missing all of them yields ≥2 structural issues.
    from nl2sql.contracts import JoinSpec
    spec = Spec(
        select=[SelectExpr(column="items.name", aggregation="COUNT", distinct=True)],
        from_tables=["items"],
        joins=[JoinSpec(table="suppliers", on_left="items.id", on_right="suppliers.id", join_type="INNER")],
        group_by=["items.kind"],
        distinct=True,
        intent_summary="items count",
    )
    evidence = Evidence(tables=["items"], columns=["items.id", "items.name"])
    initial_sql = "SELECT name FROM items"  # missing JOIN, GROUP BY, DISTINCT
    initial_exec = ExecResult(status="ok", row_count=1, columns=["name"], sample_rows=[["alpha"]])
    repaired_sql = "SELECT name FROM items WHERE 1=1"
    repaired_exec = ExecResult(status="ok", row_count=1, columns=["name"], sample_rows=[["alpha"]])

    captured = {"repair_calls": []}

    def fake_ground(*a, **kw):
        return evidence

    def fake_build(*a, **kw):
        return spec

    def fake_plan(*a, **kw):
        return Plan(steps=["items"])

    def fake_gen(*a, **kw):
        return [Candidate(candidate_id="c1", sql=initial_sql)]

    def fake_exec(_db, sql, **kw):
        return initial_exec if sql == initial_sql else repaired_exec

    def fake_verify(_spec, candidate, exec_result, **kw):
        # Both candidates have the same alignment 0.6: not strictly better.
        return VerifierReport(alignment_score=0.6, issues=[])

    def fake_repair(*args, **kw):
        candidate_arg = args[3]
        captured["repair_calls"].append(candidate_arg.sql)
        return RepairResult(
            candidate=Candidate(candidate_id=candidate_arg.candidate_id, sql=repaired_sql),
        )

    import nl2sql.cte_planner as cte_planner_module
    monkeypatch.setattr(orchestrator_module, "ground_schema", fake_ground)
    monkeypatch.setattr(orchestrator_module, "build_spec", fake_build)
    monkeypatch.setattr(orchestrator_module, "plan_sql", fake_plan)
    monkeypatch.setattr(orchestrator_module, "generate_candidates", fake_gen)
    monkeypatch.setattr(orchestrator_module, "run_sql", fake_exec)
    monkeypatch.setattr(orchestrator_module, "verify_candidate", fake_verify)
    monkeypatch.setattr(orchestrator_module, "repair_candidate", fake_repair)
    monkeypatch.setattr(cte_planner_module, "build_cte_accord", lambda *a, **kw: None)

    solution = orchestrate(task, cfg)

    # Trigger fired (≥2 structural issues): missing JOIN + missing GROUP BY
    # + missing DISTINCT.
    assert "repair_triggered_low_alignment" in solution.interaction_log
    assert captured["repair_calls"], "repair must have been invoked"
    # Repair output had identical alignment, identical exec_ok, same
    # 1-element cluster — NOT strictly better → revert to original.
    assert "repair_reverted_no_improvement" in solution.interaction_log
    assert "repair_preserved_accord" not in solution.interaction_log
    assert solution.candidate.sql == initial_sql


def test_repair_does_not_trigger_when_alignment_above_threshold(monkeypatch, sample_db):
    """When alignment >= threshold and exec ok, repair must NOT engage."""
    task = Task(task_id="1", question="list", db_id="sample", dialect="sqlite", db_path=sample_db)
    cfg = Config(
        max_candidates=1,
        max_rounds=1,
        max_repair_rounds=2,
        sample_limit=5,
        repair_alignment_threshold=0.7,
    )
    initial_exec = ExecResult(status="ok", row_count=1, columns=["name"], sample_rows=[["alpha"]])
    captured = _install_repair_test_env(
        monkeypatch,
        initial_sql="SELECT name FROM items",
        initial_exec=initial_exec,
        initial_alignment=0.9,
    )

    solution = orchestrate(task, cfg)

    assert "repair_triggered_low_alignment" not in solution.interaction_log
    assert "repair_triggered_exec_fail" not in solution.interaction_log
    assert captured["repair_calls"] == []
    assert solution.candidate.sql == "SELECT name FROM items"


def test_repair_triggers_on_exec_failure_preserved(monkeypatch, sample_db):
    """Existing behaviour: exec failure still triggers repair and is logged
    under repair_triggered_exec_fail."""
    task = Task(task_id="1", question="list", db_id="sample", dialect="sqlite", db_path=sample_db)
    cfg = Config(
        max_candidates=1,
        max_rounds=1,
        max_repair_rounds=1,
        sample_limit=5,
        repair_alignment_threshold=0.7,
    )
    initial_exec = ExecResult(status="error", error="no such column: bogus")
    captured = _install_repair_test_env(
        monkeypatch,
        initial_sql="SELECT bogus FROM items",
        initial_exec=initial_exec,
        initial_alignment=0.0,
        repaired_sql="SELECT name FROM items",
        repaired_exec=ExecResult(status="ok", row_count=1, columns=["name"], sample_rows=[["alpha"]]),
    )

    solution = orchestrate(task, cfg)

    assert "repair_triggered_exec_fail" in solution.interaction_log
    assert "repair_triggered_low_alignment" not in solution.interaction_log
    assert captured["repair_calls"], "repair_candidate should have been called"
    # On exec_fail, the original DB error is forwarded (not the verifier
    # alignment string).
    first_call = captured["repair_calls"][0]
    assert "no such column" in first_call["error_message"]


def test_repair_alignment_threshold_zero_disables_low_alignment_trigger(
    monkeypatch, sample_db
):
    """Setting repair_alignment_threshold=0.0 must disable the low-alignment
    trigger. The exec-fail trigger still fires, but a low-alignment exec_ok
    candidate is left alone."""
    task = Task(task_id="1", question="list", db_id="sample", dialect="sqlite", db_path=sample_db)
    cfg = Config(
        max_candidates=1,
        max_rounds=1,
        max_repair_rounds=2,
        sample_limit=5,
        repair_alignment_threshold=0.0,
    )
    initial_exec = ExecResult(status="ok", row_count=1, columns=["id"], sample_rows=[["1"]])
    captured = _install_repair_test_env(
        monkeypatch,
        initial_sql="SELECT id FROM items",
        initial_exec=initial_exec,
        initial_alignment=0.4,
    )

    solution = orchestrate(task, cfg)

    assert "repair_triggered_low_alignment" not in solution.interaction_log
    assert "repair_triggered_exec_fail" not in solution.interaction_log
    assert captured["repair_calls"] == []
    assert solution.candidate.sql == "SELECT id FROM items"


def test_repair_summary_counts_new_triggers():
    """Metric: repair_summary surfaces the new trigger counters."""
    from nl2sql.contracts import Decision, Solution
    from nl2sql.eval.metrics import repair_summary

    sol_low = Solution(
        task_id="t1",
        candidate=Candidate(candidate_id="c1", sql="SELECT 1"),
        decision=Decision(final_candidate_id="c1", confidence=0.5, stop_reason="x"),
        interaction_log=["repair_triggered_low_alignment", "repair_preserved_accord"],
    )
    sol_exec = Solution(
        task_id="t2",
        candidate=Candidate(candidate_id="c1", sql="SELECT 2"),
        decision=Decision(final_candidate_id="c1", confidence=0.9, stop_reason="x"),
        interaction_log=["repair_triggered_exec_fail", "repair_revised_accord"],
    )
    sol_none = Solution(
        task_id="t3",
        candidate=Candidate(candidate_id="c1", sql="SELECT 3"),
        decision=Decision(final_candidate_id="c1", confidence=0.95, stop_reason="x"),
        interaction_log=[],
    )

    sol_reverted = Solution(
        task_id="t4",
        candidate=Candidate(candidate_id="c1", sql="SELECT 4"),
        decision=Decision(final_candidate_id="c1", confidence=0.5, stop_reason="x"),
        interaction_log=["repair_triggered_low_alignment", "repair_reverted_no_improvement"],
    )

    summary = repair_summary([sol_low, sol_exec, sol_none, sol_reverted])

    assert summary["repair_triggered_low_alignment_count"] == 2
    assert summary["repair_triggered_exec_fail_count"] == 1
    assert summary["repair_engaged_count"] == 2  # outcome markers
    assert summary["repair_reverted_no_improvement_count"] == 1


def test_orchestrate_passes_competing_sql_on_structural_trigger(
    monkeypatch, sample_db
):
    """When the structural-issues path triggers repair (>=2 findings), the
    orchestrator forwards a competing exec_ok candidate's SQL to
    repair_candidate so the repair agent can compare alternatives."""
    from nl2sql.contracts import JoinSpec

    task = Task(task_id="1", question="list", db_id="sample", dialect="sqlite", db_path=sample_db)
    cfg = Config(
        max_candidates=2,
        max_rounds=1,
        max_repair_rounds=1,
        sample_limit=5,
        repair_alignment_threshold=0.0,  # disable low-alignment path
        adaptive_sampling=False,
    )
    # Spec demands JOIN + GROUP BY + DISTINCT → 3 structural issues.
    spec = Spec(
        select=[SelectExpr(column="items.name", aggregation="COUNT", distinct=True)],
        from_tables=["items"],
        joins=[JoinSpec(table="suppliers", on_left="items.id", on_right="suppliers.id", join_type="INNER")],
        group_by=["items.kind"],
        distinct=True,
        intent_summary="items count",
    )
    evidence = Evidence(tables=["items"], columns=["items.id", "items.name"])

    chosen_sql = "SELECT name FROM items"
    other_sql = "SELECT id FROM items"
    chosen_exec = ExecResult(status="ok", row_count=1, columns=["name"], sample_rows=[["alpha"]])
    other_exec = ExecResult(status="ok", row_count=1, columns=["id"], sample_rows=[["1"]])

    def fake_ground(*a, **kw):
        return evidence

    def fake_build(*a, **kw):
        return spec

    def fake_plan(*a, **kw):
        return Plan(steps=["items"])

    def fake_gen(*a, **kw):
        return [
            Candidate(candidate_id="c1", sql=chosen_sql),
            Candidate(candidate_id="c2", sql=other_sql),
        ]

    def fake_exec(_db, sql, **kw):
        return chosen_exec if sql == chosen_sql else other_exec

    def fake_verify(_spec, candidate, exec_result, **kw):
        # Both above the 0.0 threshold — only the structural path can fire.
        return VerifierReport(alignment_score=0.9 if candidate.sql == chosen_sql else 0.85, issues=[])

    captured: dict = {"repair_calls": []}

    def fake_repair(spec_arg, plan_arg, ev_arg, candidate_arg, **kwargs):
        captured["repair_calls"].append({
            "candidate_sql": candidate_arg.sql,
            "competing_sql": kwargs.get("competing_sql", ""),
            "error_message": kwargs.get("error_message", ""),
        })
        return RepairResult(
            candidate=Candidate(candidate_id=candidate_arg.candidate_id, sql=chosen_sql),
        )

    import nl2sql.cte_planner as cte_planner_module
    monkeypatch.setattr(orchestrator_module, "ground_schema", fake_ground)
    monkeypatch.setattr(orchestrator_module, "build_spec", fake_build)
    monkeypatch.setattr(orchestrator_module, "plan_sql", fake_plan)
    monkeypatch.setattr(orchestrator_module, "generate_candidates", fake_gen)
    monkeypatch.setattr(orchestrator_module, "run_sql", fake_exec)
    monkeypatch.setattr(orchestrator_module, "verify_candidate", fake_verify)
    monkeypatch.setattr(orchestrator_module, "repair_candidate", fake_repair)
    monkeypatch.setattr(cte_planner_module, "build_cte_accord", lambda *a, **kw: None)

    solution = orchestrate(task, cfg)

    assert "repair_triggered_low_alignment" in solution.interaction_log
    assert captured["repair_calls"], "repair must have been invoked"
    # Competing SQL must be populated from the other exec_ok candidate.
    competing = captured["repair_calls"][0]["competing_sql"]
    assert competing == other_sql
    # Verifier concerns include the structural findings.
    assert "missing" in captured["repair_calls"][0]["error_message"].lower()
    # solution shape valid (smoke).
    assert solution is not None
