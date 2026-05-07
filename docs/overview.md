# System Overview

This system turns natural-language questions into SQL using a Spec-first pipeline, a CTE planner for complex queries, and execution-based verification.

For a detailed agent interaction map, see `docs/agent-architecture.md`.

## Components

- CLI (`bin/nl2sql`) loads tasks and invokes the orchestrator.
- Orchestrator (`src/nl2sql/orchestrator.py`) coordinates grounding, planning, candidate generation, execution, and selection.
- Schema grounding (`src/nl2sql/agents/grounding.py`, `src/nl2sql/schema_types.py`) selects relevant tables/columns.
- Spec builder (`src/nl2sql/agents/spec.py`) creates a structured query spec.
- Candidate generator (`src/nl2sql/agents/generator.py`) turns specs into SQL candidates.
- CTE planner (`src/nl2sql/cte_planner.py`) handles complex multi-step queries and pattern-based SQL.
- Tools (`src/nl2sql/tools/exec.py`, `src/nl2sql/tools/normalize.py`) run and normalize SQL.
- Verifier and ranker (`src/nl2sql/agents/verifier.py`, `src/nl2sql/selection.py`) score and select candidates.

## Execution flow

1. Load task and schema.
2. Ground schema to relevant tables/columns.
3. Try CTE planner for complex queries.
4. If no CTE SQL (or it fails), build a Spec and generate candidates.
5. Execute candidates when possible, verify outputs, and select the best.

## Loopbacks and rescue paths

- CTE planner tries direct CTE generation, then falls back to multi-stage CTEs.
- SQLite preflight can repair SQL and retry execution.
- If CTE execution fails, the orchestrator can try a rescue pattern before falling back to the standard Spec path.
- Standard path can trigger a repair step if the best candidate fails execution.

## Pattern library policy

Patterns are general and schema-aware. They trigger based on question intent and table/column structure rather than task IDs, and avoid hard-coding gold SQL.

## Runs and artifacts

- Structured logs default to `logs/nl2sql.log` (override with `--log-path` or `NL2SQL_LOG_PATH`).
- Use shell redirection to capture benchmark output under `runs/`.
- Current benchmark status is tracked in `docs/status.md`.
