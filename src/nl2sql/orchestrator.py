from __future__ import annotations

import logging
import warnings
from typing import Optional

from .agents.generator import generate_candidates
from .agents.grounding import ground_schema
from .agents.planner import plan_sql
from .agents.repair import repair_candidate
from .agents.spec import SpecAlignmentError, build_spec
from .agents.verifier import verify_candidate
from .config import Config
from .contracts import Candidate, Decision, ExecResult, Solution, Spec, Task
from .llm import LLMClient
from .model_registry import ModelRegistry
from .selection import rank_candidates
from .tools.exec import check_exec_available, run_sql
from .tools.lint import lint_sql
from .tools.normalize import (
    detect_compact_date_columns,
    normalize_sql,
    rewrite_compact_date_predicates,
)
from .tools.schema import SchemaIndex, build_schema_index, load_schema_sqlite
from .schema_types import SchemaGraph, parse_ddl, parse_sqlite_schema
from .usage import UsageTracker

# Marker tags applied to candidate.plan when bypassing the accord/spec pool.
DIRECT_GENERATION_PLAN_TAG = "direct_generation_fallback"
NO_SQL_PLAN_TAG = "no_sql"

_DIRECT_FALLBACK_STYLES: tuple[str, ...] = ("direct", "cte", "explicit_joins", "verbose_aliases")


def _direct_fallback_prompt(task: Task, schema_text: str, style: str) -> str:
    style_hint = {
        "direct": "Write the most direct correct SQL.",
        "cte": "Use a CTE only if it materially clarifies the query.",
        "explicit_joins": "Prefer explicit JOIN clauses.",
        "verbose_aliases": "Use readable aliases for intermediate expressions.",
    }.get(style, "Write the most direct correct SQL.")
    return (
        "You are SQLGen. The structured spec/accord builder failed to align with the schema; "
        "produce SQL directly from the question and full schema.\n"
        "Return JSON with a single key 'sql'.\n\n"
        f"Question: {task.question}\n"
        f"Dialect: {task.dialect}\n"
        f"Schema:\n{schema_text}\n\n"
        f"{style_hint}\n"
    )


def _generate_direct_fallback_candidates(
    task: Task,
    schema_text: Optional[str],
    llm: Optional[LLMClient],
    registry: Optional[ModelRegistry],
    num_candidates: int,
    column_samples: Optional[dict[str, list[str]]] = None,
) -> list[Candidate]:
    """LLM-driven fallback when the accord builder cannot align with the schema.

    Mirrors the A0/A4 direct-prompt path in eval/ablation.py. Emitted candidates
    carry plan=DIRECT_GENERATION_PLAN_TAG so downstream metrics can distinguish
    them from accord-driven candidates. Returns a single ``no_sql`` placeholder
    (score 0, empty SQL) when no LLM is reachable rather than fabricating a
    SELECT * heuristic.
    """
    complete_json = None
    if registry is not None:
        try:
            from .model_registry import ModelRole
            provider = registry.get_with_fallback(ModelRole.SQL_GENERATOR)
            complete_json = provider.complete_json
        except Exception:
            complete_json = None
    if complete_json is None and llm is not None:
        complete_json = llm.complete_json

    if complete_json is None or not schema_text:
        return [Candidate(candidate_id="c1", sql="", plan=NO_SQL_PLAN_TAG, score=0.0)]

    yyyymm_targets = detect_compact_date_columns(column_samples)

    candidates: list[Candidate] = []
    target = max(1, num_candidates)
    for idx in range(target):
        style = _DIRECT_FALLBACK_STYLES[idx % len(_DIRECT_FALLBACK_STYLES)]
        try:
            payload = complete_json(_direct_fallback_prompt(task, schema_text, style))
        except Exception as exc:
            logging.getLogger("nl2sql").warning("direct-generation fallback call failed: %s", exc)
            continue
        sql = ""
        if isinstance(payload, dict):
            sql = str(payload.get("sql", ""))
        if yyyymm_targets and sql:
            sql = rewrite_compact_date_predicates(sql, yyyymm_targets)
        sql = normalize_sql(sql, dialect=task.dialect)
        if not sql:
            continue
        candidates.append(
            Candidate(
                candidate_id=f"c{len(candidates) + 1}",
                sql=sql,
                plan=DIRECT_GENERATION_PLAN_TAG,
            )
        )

    if not candidates:
        return [Candidate(candidate_id="c1", sql="", plan=NO_SQL_PLAN_TAG, score=0.0)]
    return candidates


def _solve_direct_generation_fallback(
    task: Task,
    cfg: Config,
    *,
    schema_text: Optional[str],
    llm: Optional[LLMClient],
    registry: Optional[ModelRegistry],
    can_execute: bool,
    skip_reason: Optional[str],
    interaction_log: list[str],
    column_samples: Optional[dict[str, list[str]]] = None,
) -> Solution:
    """Build a Solution via direct LLM generation when the accord builder fails.

    Candidates are tagged with plan=DIRECT_GENERATION_PLAN_TAG (or
    NO_SQL_PLAN_TAG when no LLM is reachable). The Solution carries
    stop_reason='direct_generation_fallback' and spec=None.
    """
    logger = logging.getLogger("nl2sql")
    candidates = _generate_direct_fallback_candidates(
        task,
        schema_text,
        llm,
        registry,
        num_candidates=cfg.max_candidates,
        column_samples=column_samples,
    )

    executed: list[Candidate] = []
    for candidate in candidates:
        if candidate.plan == NO_SQL_PLAN_TAG or not candidate.sql:
            candidate.exec_result = ExecResult(status="error", error="no_sql: spec/accord alignment failed and no LLM available")
            candidate.score = 0.0
            executed.append(candidate)
            continue
        if lint_sql(candidate.sql, task.dialect):
            candidate.exec_result = ExecResult(status="error", error="lint_failed")
            candidate.score = 0.0
            executed.append(candidate)
            continue
        if can_execute and task.db_path is not None:
            candidate.exec_result = run_sql(
                task.db_path,
                candidate.sql,
                timeout_s=cfg.exec_timeout_s,
                row_limit=cfg.sample_limit,
                dialect=task.dialect,
            )
        else:
            candidate.exec_result = ExecResult(status="error", error=f"execution skipped: {skip_reason}")
        # Score: 1.0 for ok-execution, 0.0 otherwise. We deliberately do not
        # invoke the verifier here because there is no spec to verify against.
        candidate.score = 1.0 if (candidate.exec_result and candidate.exec_result.status == "ok") else 0.0
        executed.append(candidate)

    # Pick the best by score, ties broken by execution status.
    best = max(executed, key=lambda c: (c.score, 1 if (c.exec_result and c.exec_result.status == "ok") else 0))
    confidence = best.score
    stop_reason = "direct_generation_fallback"
    interaction_log.append("spec_alignment_failed_direct_fallback")
    logger.warning(
        "spec/accord alignment failed; emitted %d direct-generation candidate(s), best score=%.3f plan=%s",
        len(executed),
        confidence,
        best.plan,
    )
    return Solution(
        task_id=task.task_id,
        candidate=best,
        decision=Decision(
            final_candidate_id=best.candidate_id,
            confidence=confidence,
            stop_reason=stop_reason,
        ),
        spec=None,
        interaction_log=interaction_log,
    )


def _score_candidates(
    task: Task,
    cfg: Config,
    spec: Spec,
    candidates: list[Candidate],
    *,
    llm: Optional[LLMClient],
    registry: Optional[ModelRegistry],
    can_execute: bool,
    skip_reason: Optional[str],
) -> tuple[list[Candidate], int, int]:
    scored_candidates: list[Candidate] = []
    verified_count = 0
    lint_failed = 0

    for candidate in candidates:
        issues = lint_sql(candidate.sql, task.dialect)
        if issues:
            lint_failed += 1
            continue

        if not can_execute:
            candidate.exec_result = ExecResult(status="error", error=f"execution skipped: {skip_reason}")
        else:
            assert task.db_path is not None
            candidate.exec_result = run_sql(
                task.db_path,
                candidate.sql,
                timeout_s=cfg.exec_timeout_s,
                row_limit=cfg.sample_limit,
                dialect=task.dialect,
            )

        candidate.verifier = verify_candidate(
            spec,
            candidate,
            candidate.exec_result,
            llm=llm,
            registry=registry,
            question=task.question,
            dialect=task.dialect,
        )
        candidate.score = candidate.verifier.alignment_score
        scored_candidates.append(candidate)
        verified_count += 1

    return scored_candidates, verified_count, lint_failed


def _detect_structural_issues(spec: Spec, candidate: Candidate) -> list[str]:
    """Lightweight structural checks against the accord.

    Flags issues the verifier alignment may smooth over: missing JOINs the
    accord required, missing GROUP BY for aggregate queries, and missing
    DISTINCT when the spec asks for it. Returns a list of human-readable
    issue strings (empty when nothing flagged).
    """
    issues: list[str] = []
    sql_lower = (candidate.sql or "").lower()

    # Missing JOIN: spec requires joins but SQL has no JOIN keyword.
    if spec.joins and "join" not in sql_lower:
        required_tables = sorted({j.table for j in spec.joins if j.table})
        if required_tables:
            issues.append(
                f"missing JOIN to expected bridge table(s): {', '.join(required_tables)}"
            )
        else:
            issues.append("missing JOIN required by accord")

    # Missing GROUP BY for aggregate queries.
    has_aggregate = any(
        (e.aggregation or "").upper() in {"COUNT", "SUM", "AVG", "MIN", "MAX", "COUNT_DISTINCT"}
        for e in spec.select
    )
    has_non_agg_select = any(
        not (e.aggregation or "") and e.column not in ("", "*") for e in spec.select
    )
    if spec.group_by and "group by" not in sql_lower:
        issues.append(f"missing GROUP BY {', '.join(spec.group_by)}")
    elif has_aggregate and has_non_agg_select and "group by" not in sql_lower:
        issues.append("missing GROUP BY for aggregate query with non-aggregated select")

    # Missing DISTINCT.
    spec_wants_distinct = spec.distinct or any(e.distinct for e in spec.select)
    if spec_wants_distinct and "distinct" not in sql_lower:
        issues.append("missing DISTINCT relative to accord")

    return issues


def _minority_cluster_with_better_alternative(
    best: Candidate, scored: list[Candidate]
) -> Optional[Candidate]:
    """Return a candidate from a different exec_ok cluster with higher alignment.

    Triggers when the chosen ``best`` is in a cluster smaller than half the
    total executed candidates AND another cluster has a candidate with strictly
    higher alignment_score. Returns that competing candidate (best in its own
    cluster) so the caller can pass it to repair as ``competing_sql``. Returns
    None when the condition does not hold.
    """
    from .tools.exec import fingerprint_result as _fp

    if best.exec_result is None or best.exec_result.status != "ok":
        return None

    clusters: dict[str, list[Candidate]] = {}
    for c in scored:
        if c.exec_result is not None and c.exec_result.status == "ok":
            fp = _fp(c.exec_result.columns, c.exec_result.sample_rows)
            clusters.setdefault(fp, []).append(c)

    total_exec = sum(len(v) for v in clusters.values())
    if total_exec == 0:
        return None

    best_fp = _fp(best.exec_result.columns, best.exec_result.sample_rows)
    best_cluster_size = len(clusters.get(best_fp, []))
    if best_cluster_size * 2 >= total_exec:
        return None  # not a minority cluster

    def _alignment(c: Candidate) -> float:
        if c.verifier is not None:
            return c.verifier.alignment_score
        return c.score

    best_alignment = _alignment(best)
    competitor: Optional[Candidate] = None
    competitor_alignment = best_alignment
    for fp, members in clusters.items():
        if fp == best_fp:
            continue
        top = max(members, key=_alignment)
        if _alignment(top) > competitor_alignment:
            competitor = top
            competitor_alignment = _alignment(top)
    return competitor


def _format_verifier_concerns(
    candidate: Candidate, structural_issues: list[str]
) -> str:
    """Build a concise concerns string for the repair agent.

    Combines the verifier's alignment_score and listed issues with any
    structural rule-based findings so the repair prompt can target them.
    """
    parts: list[str] = []
    if candidate.verifier is not None:
        parts.append(f"alignment {candidate.verifier.alignment_score:.2f}")
        for issue in candidate.verifier.issues[:5]:
            parts.append(str(issue))
    for issue in structural_issues:
        parts.append(issue)
    return "; ".join(p for p in parts if p)


def _candidate_alignment(candidate: Candidate) -> float:
    if candidate.verifier is not None:
        return candidate.verifier.alignment_score
    return candidate.score


def _candidate_cluster_size(
    candidate: Candidate, scored: list[Candidate]
) -> int:
    """Return the size of the exec_ok cluster that ``candidate`` belongs to.

    Returns 0 when the candidate did not execute successfully or when no
    other candidate shares its fingerprint. Used by the repair safety net to
    detect candidates that drift away from a consensus output.
    """
    from .tools.exec import fingerprint_result as _fp

    if candidate.exec_result is None or candidate.exec_result.status != "ok":
        return 0
    target_fp = _fp(candidate.exec_result.columns, candidate.exec_result.sample_rows)
    return sum(
        1
        for c in scored
        if c.exec_result is not None
        and c.exec_result.status == "ok"
        and _fp(c.exec_result.columns, c.exec_result.sample_rows) == target_fp
    )


def _repair_is_strictly_better(
    original: Candidate, repaired: Candidate, scored: list[Candidate]
) -> bool:
    """Safety net: accept repair only if it improves on a hard axis.

    The repaired candidate is considered strictly better when ANY of the
    following hold AND no axis regresses:

    - alignment_score is strictly higher than the original.
    - exec_ok flipped from False to True (recovery from a failed query).
    - the repaired candidate joined a strictly larger fingerprint cluster
      among the previously scored candidates.

    Regressions on exec_ok (True -> False) or alignment (strictly lower)
    veto acceptance regardless of other improvements.
    """
    orig_exec_ok = (
        original.exec_result is not None and original.exec_result.status == "ok"
    )
    new_exec_ok = (
        repaired.exec_result is not None and repaired.exec_result.status == "ok"
    )

    # Regression veto: never accept a candidate that breaks execution.
    if orig_exec_ok and not new_exec_ok:
        return False

    orig_alignment = _candidate_alignment(original)
    new_alignment = _candidate_alignment(repaired)
    # Regression veto: never accept a strictly worse alignment.
    if new_alignment < orig_alignment:
        return False

    if new_alignment > orig_alignment:
        return True
    if new_exec_ok and not orig_exec_ok:
        return True

    # Cluster-size axis: only meaningful when both executed successfully.
    if orig_exec_ok and new_exec_ok:
        orig_cluster = _candidate_cluster_size(original, scored)
        new_cluster = _candidate_cluster_size(repaired, scored)
        if new_cluster > orig_cluster:
            return True

    return False


def orchestrate(
    task: Task,
    cfg: Config,
    llm: Optional[LLMClient] = None,
    registry: Optional[ModelRegistry] = None,
    schema_text: Optional[str] = None,
    schema_index: Optional[SchemaIndex] = None,
    tracker: Optional[UsageTracker] = None,
) -> Solution:
    logger = logging.getLogger("nl2sql")
    cfg.validate()
    logger.info("orchestrate start task_id=%s dialect=%s", task.task_id, task.dialect)

    # Handle registry/llm compatibility
    # Priority: registry > llm > None
    if registry is not None and llm is not None:
        logger.warning("both llm and registry provided; using registry, ignoring llm")
    if registry is None and llm is not None:
        registry = ModelRegistry.from_llm_client(llm)
    elif registry is not None and llm is None:
        # TODO(phase4): Remove this shim once agents use registry directly.
        # Currently agents expect LLMClient, so we create a wrapper.
        # This loses: role-based routing, capabilities, cost tracking per-model.
        if registry.default is not None:
            from .llm import LLMClient as _LLMClient
            llm = _LLMClient(
                complete_fn=registry.default.complete,
                name=registry.default.model_id,
                tracker=registry.default.tracker,
            )
    # If both None, llm stays None (agents use heuristics)
    if tracker is None:
        tracker = UsageTracker(cfg.cost_cap_usd, cfg.wall_time_cap_s)
    schema_graph: Optional[SchemaGraph] = None
    if schema_index is None:
        if schema_text is None:
            if task.db_path is None:
                raise ValueError("schema_text or db_path is required")
            if task.dialect.lower() != "sqlite":
                raise ValueError("schema_text is required for non-sqlite dialects")
            schema_text = load_schema_sqlite(task.db_path)
        schema_index = build_schema_index(schema_text)

    # Always try to parse schema for type checking
    # For SQLite, always parse directly from DB (load_schema_sqlite returns listing, not DDL)
    if task.db_path is not None and task.dialect.lower() == "sqlite":
        schema_graph = parse_sqlite_schema(task.db_path)
    elif schema_text is not None and "create table" in schema_text.lower():
        schema_graph = parse_ddl(schema_text)

    logger.debug("schema tables=%d", len(schema_index.tables))
    if schema_graph:
        logger.debug("schema_graph tables=%d fks=%d", len(schema_graph.tables), len(schema_graph.foreign_keys))

    can_execute, skip_reason = check_exec_available(task.dialect, task.db_path)
    if not can_execute and skip_reason is not None:
        warnings.warn(f"execution skipped: {skip_reason}", RuntimeWarning)
        logger.warning("execution skipped: %s", skip_reason)

    evidence = ground_schema(task, schema_index, schema_graph=schema_graph, llm=llm, registry=registry)
    logger.info("grounding: tables=%s columns=%d values=%d", evidence.tables, len(evidence.columns), len(evidence.values))

    # Raw CTE SQL generation before accord validation is intentionally disabled.
    # The contract must be built and validated before any SQL enters the pool.
    # --- Classify query for specialized agent routing ---
    from .query_classifier import classify_query, QueryType
    classification = classify_query(task.question)

    # Try to build spec, re-grounding if needed
    from .agents.spec import GroundingError
    exclude_tables: list[str] = []
    max_grounding_retries = 2
    spec: Optional[Spec] = None
    spec_alignment_failed = False
    spec_alignment_error: Optional[SpecAlignmentError] = None

    for grounding_attempt in range(max_grounding_retries + 1):
        try:
            # Route to specialized agent if needed
            if classification.query_type == QueryType.ANTI_JOIN and schema_graph is not None:
                from .agents.anti_join import build_anti_join_spec
                try:
                    spec = build_anti_join_spec(task, evidence, schema_graph, llm=llm, registry=registry)
                    logger.info("used anti-join agent for exclusion query")
                    break
                except Exception as e:
                    logger.warning("anti-join agent failed, falling back to standard: %s", e)
                    # Fall through to standard spec

            if classification.query_type in (QueryType.SET_INTERSECT, QueryType.SET_EXCEPT, QueryType.SET_UNION) and schema_graph is not None:
                from .agents.set_ops import build_set_ops_spec
                try:
                    spec = build_set_ops_spec(task, evidence, schema_graph, llm=llm, registry=registry)
                    logger.info("used set-ops agent for %s query", classification.query_type.value)
                    break
                except Exception as e:
                    logger.warning("set-ops agent failed, falling back to standard: %s", e)
                    # Fall through to standard spec

            if classification.query_type == QueryType.RANKING and schema_graph is not None:
                from .agents.ranking import build_ranking_spec
                try:
                    spec = build_ranking_spec(task, evidence, schema_graph, llm=llm, registry=registry)
                    logger.info("used ranking agent for ranking query")
                    break
                except Exception as e:
                    logger.warning("ranking agent failed, falling back to standard: %s", e)
                    # Fall through to standard spec

            if schema_text and schema_graph is not None:
                from .cte_planner import build_cte_accord

                try:
                    spec = build_cte_accord(
                        task,
                        evidence,
                        schema_text,
                        schema_graph,
                        llm=llm,
                        registry=registry,
                    )
                    if spec is not None:
                        logger.info("used cte planner for validated accord decomposition")
                        break
                except Exception as e:
                    logger.warning("cte planner failed, falling back to standard: %s", e)

            spec = build_spec(task, evidence, llm=llm, schema=schema_graph, registry=registry)
            break  # Success
        except SpecAlignmentError as e:
            # Accord builder exhausted alignment retries. Do not pollute the
            # candidate pool with phantom heuristic SQL — break out and route
            # the task to direct LLM generation below.
            logger.warning(
                "spec alignment failed after %d attempts (last_error=%s); routing to direct-generation fallback",
                e.attempts,
                e.last_error,
            )
            spec_alignment_failed = True
            spec_alignment_error = e
            break
        except GroundingError as e:
            if grounding_attempt < max_grounding_retries:
                # Re-ground with bad tables excluded
                logger.warning("grounding failed, excluding tables %s and retrying", e.bad_tables)
                exclude_tables.extend(e.bad_tables)
                evidence = ground_schema(task, schema_index, exclude_tables=exclude_tables, schema_graph=schema_graph, llm=llm, registry=registry)
                logger.info("re-grounding: tables=%s columns=%d", evidence.tables, len(evidence.columns))
            else:
                # Give up - let it fall through
                logger.error("grounding failed after %d retries, no valid tables found", max_grounding_retries)
                raise

    if spec_alignment_failed:
        # Route to direct LLM generation with full schema text + question.
        # Tagged candidates make this distinguishable in metrics later.
        return _solve_direct_generation_fallback(
            task,
            cfg,
            schema_text=schema_text,
            llm=llm,
            registry=registry,
            can_execute=can_execute,
            skip_reason=skip_reason,
            interaction_log=[
                f"spec_alignment_error: {spec_alignment_error.last_error}"
                if spec_alignment_error and spec_alignment_error.last_error
                else "spec_alignment_error"
            ],
            column_samples=evidence.column_samples,
        )

    if spec is None:
        raise RuntimeError("Failed to build spec")
    logger.info("spec: select=%d where=%d group_by=%d order_by=%d limit=%s",
                len(spec.select), len(spec.where), len(spec.group_by), len(spec.order_by), spec.limit)
    logger.debug("spec intent=%s", spec.intent_summary[:80] if spec.intent_summary else "")

    plan = plan_sql(spec, evidence, llm=llm, registry=registry)
    logger.info("plan: steps=%d", len(plan.steps))

    # Retrieve few-shot examples if available
    few_shot_text = ""
    try:
        from .example_bank import build_example_bank, retrieve_examples, format_examples_for_prompt
        from pathlib import Path
        examples_path = Path(__file__).parent.parent.parent / "data" / "examples" / "seed_examples.json"
        if examples_path.exists():
            bank = build_example_bank(examples_path)
            examples = retrieve_examples(bank, task.question, linked_tables=evidence.tables, k=3)
            few_shot_text = format_examples_for_prompt(examples)
            if few_shot_text:
                logger.info("retrieved %d few-shot examples", len(examples))
    except Exception as e:
        logger.debug("few-shot example retrieval failed: %s", e)

    interaction_log: list[str] = []
    history = task.meta.get("history") if task.meta else None
    if history and cfg.enable_interaction:
        interaction_log.append(f"history: {history}")
    if spec.ambiguities and cfg.enable_interaction:
        interaction_log.append("clarification_needed")

    best_candidate = None
    confidence = 0.0
    stop_reason = "max_rounds"

    original_max = cfg.max_candidates
    for round_idx in range(cfg.max_rounds):
        try:
            tracker.check()
        except RuntimeError:
            stop_reason = "budget_exceeded"
            break
        if round_idx == 0 and cfg.adaptive_sampling:
            # Start with fewer candidates; expand later if no consensus
            cfg.max_candidates = min(cfg.initial_candidates, original_max)
        elif round_idx > 0:
            cfg.max_candidates = cfg.scale_mode.max_candidates
            tracker.cost_cap_usd = max(tracker.cost_cap_usd, cfg.scale_mode.cost_cap_usd)
            tracker.wall_time_cap_s = max(tracker.wall_time_cap_s, cfg.scale_mode.wall_time_cap_s)
        logger.info("round=%d max_candidates=%d", round_idx + 1, cfg.max_candidates)
        candidates = generate_candidates(spec, plan, evidence, cfg, llm=llm, dialect=task.dialect, question=task.question, registry=registry, few_shot_text=few_shot_text)
        logger.info("generation: candidates=%d", len(candidates))
        scored_candidates: list[Candidate] = []
        verified_count = 0
        lint_failed = 0
        for candidate in candidates:
            try:
                tracker.check()
            except RuntimeError:
                stop_reason = "budget_exceeded"
                break
            issues = lint_sql(candidate.sql, task.dialect)
            if issues:
                logger.debug("candidate=%s lint_issues=%d", candidate.candidate_id, len(issues))
                lint_failed += 1
                continue
            if not can_execute:
                candidate.exec_result = ExecResult(status="error", error=f"execution skipped: {skip_reason}")
                candidate.verifier = verify_candidate(
                    spec, candidate, candidate.exec_result,
                    llm=llm, registry=registry,
                    question=task.question, dialect=task.dialect,
                )
                candidate.score = candidate.verifier.alignment_score
                scored_candidates.append(candidate)
                verified_count += 1
                continue
            assert task.db_path is not None
            exec_result = run_sql(
                task.db_path,
                candidate.sql,
                timeout_s=cfg.exec_timeout_s,
                row_limit=cfg.sample_limit,
                dialect=task.dialect,
            )
            candidate.exec_result = exec_result
            candidate.verifier = verify_candidate(
                spec, candidate, exec_result,
                llm=llm, registry=registry,
                question=task.question, dialect=task.dialect,
            )
            candidate.score = candidate.verifier.alignment_score
            scored_candidates.append(candidate)
            verified_count += 1
            logger.debug(
                "candidate=%s exec_status=%s score=%.3f",
                candidate.candidate_id,
                exec_result.status,
                candidate.score,
            )

        # Summary after verification loop
        if scored_candidates:
            scores = [c.score for c in scored_candidates]
            exec_ok = sum(1 for c in scored_candidates if c.exec_result and c.exec_result.status == "ok")
            logger.info("verification: verified=%d lint_failed=%d exec_ok=%d scores=[%.2f-%.2f]",
                       verified_count, lint_failed, exec_ok, min(scores), max(scores))
        if stop_reason == "budget_exceeded" and scored_candidates:
            best_candidate = rank_candidates(scored_candidates, cfg)
            confidence = best_candidate.score
            break
        if stop_reason == "budget_exceeded":
            if candidates and best_candidate is None:
                best_candidate = candidates[0]
                best_candidate.exec_result = ExecResult(status="error", error="budget_exceeded")
                best_candidate.verifier = verify_candidate(
                    spec, best_candidate, best_candidate.exec_result,
                    llm=llm, registry=registry,
                    question=task.question, dialect=task.dialect,
                )
                best_candidate.score = best_candidate.verifier.alignment_score
                confidence = best_candidate.score
                logger.warning("budget exceeded; using fallback candidate=%s", best_candidate.candidate_id)
            break
        if not scored_candidates:
            stop_reason = "no_candidates"
            break

        # Adaptive sampling: stop after round 1 only when early consensus forms.
        # Otherwise continue to round 2 with the larger paper-defined budget.
        if round_idx == 0 and cfg.adaptive_sampling and cfg.max_candidates < original_max:
            from .tools.exec import fingerprint_result as _fp
            _clusters: dict[str, int] = {}
            for sc in scored_candidates:
                if sc.exec_result and sc.exec_result.status == "ok":
                    fp = _fp(sc.exec_result.columns, sc.exec_result.sample_rows)
                    _clusters[fp] = _clusters.get(fp, 0) + 1
            largest_cluster = max(_clusters.values()) if _clusters else 0
            if largest_cluster >= cfg.consensus_threshold and max(c.score for c in scored_candidates) >= cfg.early_stop_confidence:
                logger.info("early consensus: cluster_size=%d >= threshold=%d, stopping",
                           largest_cluster, cfg.consensus_threshold)
                stop_reason = "early_consensus"
            elif round_idx + 1 < cfg.max_rounds:
                best_candidate = rank_candidates(scored_candidates, cfg)
                confidence = best_candidate.score
                logger.info(
                    "no early consensus (largest_cluster=%d < threshold=%d), continuing to round %d with %d candidates",
                    largest_cluster,
                    cfg.consensus_threshold,
                    round_idx + 2,
                    cfg.scale_mode.max_candidates,
                )
                continue

        best_candidate = rank_candidates(scored_candidates, cfg)

        # --- Repair trigger evaluation ---------------------------------
        # Repair fires when ANY of the following hold:
        #   1. The chosen candidate failed to execute (existing behaviour).
        #   2. low_alignment: ALL of the following must hold simultaneously:
        #        a. cfg.repair_alignment_threshold > 0.0, AND
        #        b. verifier alignment_score < threshold, AND
        #        c. the chosen candidate is NOT in the single largest
        #           fingerprint cluster (i.e. it sits in a minority cluster
        #           per ``_minority_cluster_with_better_alternative``), AND
        #        d. a competitor exists in another cluster with strictly
        #           higher alignment (returned by the same helper).
        #      Rationale: when the chosen candidate is in the consensus
        #      cluster it is most likely correct and repair is harmful.
        #   3. structural_issues: at least TWO rule-based structural
        #      findings (missing JOIN / GROUP BY / DISTINCT) — a single
        #      finding is too noisy and was empirically shown to fire on
        #      candidates that already encode the joins via subqueries.
        # When triggered on (2)-(3), the repair agent receives the verifier's
        # concerns as the "error" payload and a competing-cluster candidate
        # (if any) as competing_sql for contrast. After repair runs the
        # ``_repair_is_strictly_better`` safety net rejects any output that
        # does not improve on alignment, exec_ok, or cluster size.
        trigger_reason: Optional[str] = None
        gate_competitor: Optional[Candidate] = None
        gate_structural_issues: list[str] = []
        exec_failed = (
            best_candidate.exec_result is not None
            and best_candidate.exec_result.status != "ok"
        )
        if can_execute and cfg.max_repair_rounds > 0 and best_candidate.exec_result is not None:
            if exec_failed:
                trigger_reason = "exec_fail"
            else:
                alignment = (
                    best_candidate.verifier.alignment_score
                    if best_candidate.verifier is not None
                    else best_candidate.score
                )
                threshold_enabled = cfg.repair_alignment_threshold > 0.0
                below_threshold = (
                    threshold_enabled
                    and alignment < cfg.repair_alignment_threshold
                )
                competitor = _minority_cluster_with_better_alternative(
                    best_candidate, scored_candidates
                )
                structural_issues = _detect_structural_issues(spec, best_candidate)
                # Tightened low-alignment gate: ALL conditions must hold.
                if below_threshold and competitor is not None:
                    trigger_reason = "low_alignment"
                    gate_competitor = competitor
                # Structural-only gate now requires at least 2 findings.
                elif len(structural_issues) >= 2:
                    trigger_reason = "low_alignment"
                    gate_structural_issues = structural_issues

        if trigger_reason is not None:
            # Find a competing candidate for contrast.
            #   - exec_fail: best exec_ok candidate with different SQL
            #   - low_alignment: prefer the higher-aligned competing-cluster
            #     candidate from the gate (when present); otherwise fall back
            #     to any other exec_ok candidate.
            competing_candidate: Optional[Candidate] = gate_competitor
            if competing_candidate is None:
                for sc in scored_candidates:
                    if (
                        sc.exec_result
                        and sc.exec_result.status == "ok"
                        and sc.sql != best_candidate.sql
                    ):
                        competing_candidate = sc
                        break
            competing_sql = competing_candidate.sql if competing_candidate else ""

            # Reuse already-computed structural issues when possible.
            structural_issues = (
                gate_structural_issues
                if gate_structural_issues
                else _detect_structural_issues(spec, best_candidate)
            )
            verifier_concerns = _format_verifier_concerns(best_candidate, structural_issues)
            # Snapshot for the safety net below.
            pre_repair_candidate = best_candidate
            pre_repair_scored = list(scored_candidates)

            interaction_log.append(f"repair_triggered_{trigger_reason}")
            logger.info(
                "repair: trigger=%s alignment=%.2f structural_issues=%d competitor=%s",
                trigger_reason,
                (
                    best_candidate.verifier.alignment_score
                    if best_candidate.verifier is not None
                    else best_candidate.score
                ),
                len(structural_issues),
                "yes" if competing_sql else "no",
            )

            seen_fingerprints: set[str] = set()
            repair_target = best_candidate
            for repair_round in range(cfg.max_repair_rounds):
                if trigger_reason == "exec_fail":
                    error_msg = repair_target.exec_result.error if repair_target.exec_result else ""
                else:
                    # Pass verifier concerns rather than an exec error so the
                    # repair agent knows what to address.
                    error_msg = verifier_concerns
                logger.info(
                    "repair round %d/%d: candidate=%s score=%.2f trigger=%s error=%s",
                    repair_round + 1,
                    cfg.max_repair_rounds,
                    repair_target.candidate_id,
                    repair_target.score,
                    trigger_reason,
                    (error_msg or "")[:80],
                )
                repair_result = repair_candidate(
                    spec, plan, evidence, repair_target,
                    llm=llm, dialect=task.dialect, registry=registry,
                    question=task.question,
                    error_message=error_msg or "",
                    competing_sql=competing_sql,
                )
                repaired = repair_result.candidate

                # Stop if repair produced same SQL (fingerprint check)
                from .tools.normalize import normalize_sql
                fp = normalize_sql(repaired.sql, dialect=task.dialect)
                if fp in seen_fingerprints:
                    logger.info("repair: repeated SQL, stopping")
                    break
                seen_fingerprints.add(fp)

                if repair_result.intent_issue:
                    try:
                        revised_meta = dict(task.meta or {})
                        prior_feedback = revised_meta.get("repair_feedback")
                        if prior_feedback:
                            if isinstance(prior_feedback, list):
                                revised_meta["repair_feedback"] = [
                                    *prior_feedback,
                                    repair_result.intent_issue,
                                ]
                            else:
                                revised_meta["repair_feedback"] = [
                                    str(prior_feedback),
                                    repair_result.intent_issue,
                                ]
                        else:
                            revised_meta["repair_feedback"] = repair_result.intent_issue

                        revised_task = Task(
                            task_id=task.task_id,
                            question=task.question,
                            db_id=task.db_id,
                            dialect=task.dialect,
                            db_path=task.db_path,
                            gold_sql=task.gold_sql,
                            meta=revised_meta,
                        )
                        revised_spec = build_spec(
                            revised_task,
                            evidence,
                            llm=llm,
                            schema=schema_graph,
                            registry=registry,
                        )
                        revised_plan = plan_sql(revised_spec, evidence, llm=llm, registry=registry)
                        revised_candidates = generate_candidates(
                            revised_spec,
                            revised_plan,
                            evidence,
                            cfg,
                            llm=llm,
                            dialect=task.dialect,
                            question=task.question,
                            registry=registry,
                            few_shot_text=few_shot_text,
                        )
                        revised_scored, _verified, _lint_failed = _score_candidates(
                            task,
                            cfg,
                            revised_spec,
                            revised_candidates,
                            llm=llm,
                            registry=registry,
                            can_execute=can_execute,
                            skip_reason=skip_reason,
                        )
                        if revised_scored:
                            revised_best = rank_candidates(revised_scored, cfg)
                            if revised_best.score > best_candidate.score:
                                logger.info(
                                    "repair: revised accord improved %.2f -> %.2f",
                                    best_candidate.score,
                                    revised_best.score,
                                )
                                interaction_log.append("repair_revised_accord")
                                spec = revised_spec
                                plan = revised_plan
                                best_candidate = revised_best
                                break
                            logger.info(
                                "repair: revised accord did not improve (%.2f vs %.2f)",
                                revised_best.score,
                                best_candidate.score,
                            )
                    except Exception as exc:
                        logger.warning("repair: revised accord generation failed: %s", exc)
                    repair_target = repaired
                    continue

                assert task.db_path is not None
                repaired_exec = run_sql(
                    task.db_path,
                    repaired.sql,
                    timeout_s=cfg.exec_timeout_s,
                    row_limit=cfg.sample_limit,
                    dialect=task.dialect,
                )
                repaired.exec_result = repaired_exec
                repaired.verifier = verify_candidate(
                    spec, repaired, repaired_exec,
                    llm=llm, registry=registry,
                    question=task.question, dialect=task.dialect,
                )
                repaired.score = repaired.verifier.alignment_score
                # Safety net: only accept the repair output when it strictly
                # improves alignment, exec_ok, or cluster size relative to
                # the pre-repair candidate. Otherwise revert to the original.
                if _repair_is_strictly_better(
                    pre_repair_candidate, repaired, pre_repair_scored
                ):
                    logger.info(
                        "repair: improved %.2f -> %.2f",
                        pre_repair_candidate.score,
                        repaired.score,
                    )
                    interaction_log.append("repair_preserved_accord")
                    best_candidate = repaired
                    break
                else:
                    logger.info(
                        "repair: reverted, no strict improvement (%.2f vs %.2f)",
                        repaired.score,
                        pre_repair_candidate.score,
                    )
                    interaction_log.append("repair_reverted_no_improvement")
                    # Keep best_candidate pinned to the pre-repair winner so
                    # subsequent rounds (and the final solution) carry the
                    # safe choice, not the rejected repair output.
                    best_candidate = pre_repair_candidate
                    repair_target = repaired
        confidence = best_candidate.score
        if confidence >= cfg.early_stop_confidence:
            stop_reason = "early_stop_confidence"
            break
    cfg.max_candidates = original_max

    if best_candidate is None:
        fallback = generate_candidates(spec, plan, evidence, cfg, llm=None, dialect=task.dialect, question=task.question)
        best_candidate = fallback[0]
        if can_execute:
            assert task.db_path is not None
            exec_result = run_sql(
                task.db_path,
                best_candidate.sql,
                timeout_s=cfg.exec_timeout_s,
                row_limit=cfg.sample_limit,
                dialect=task.dialect,
            )
            best_candidate.exec_result = exec_result
            best_candidate.verifier = verify_candidate(
                spec, best_candidate, exec_result,
                llm=llm, registry=registry,
                question=task.question, dialect=task.dialect,
            )
            best_candidate.score = best_candidate.verifier.alignment_score
        else:
            best_candidate.exec_result = ExecResult(status="error", error=f"execution skipped: {skip_reason}")
            best_candidate.verifier = verify_candidate(
                spec, best_candidate, best_candidate.exec_result,
                llm=llm, registry=registry,
                question=task.question, dialect=task.dialect,
            )
            best_candidate.score = best_candidate.verifier.alignment_score
        confidence = best_candidate.score
        stop_reason = "fallback_no_candidates"
        logger.warning("no candidates produced; using heuristic fallback")

    decision = Decision(
        final_candidate_id=best_candidate.candidate_id,
        confidence=confidence,
        stop_reason=stop_reason,
    )
    logger.info("decision candidate=%s confidence=%.3f stop_reason=%s", best_candidate.candidate_id, confidence, stop_reason)
    return Solution(
        task_id=task.task_id,
        candidate=best_candidate,
        decision=decision,
        spec=spec,
        interaction_log=interaction_log,
    )
