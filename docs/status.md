# Status

Date: 2026-05-04

## Benchmarks

- BIRD Mini-Dev: 500 tasks (SQLite, locally executable). **Primary benchmark.**
- Spider 1.0: SQLite, locally executable. Sanity check.
- Spider2-Lite: 547 total / 256 with gold SQL — predominantly Snowflake/BigQuery; not used as a primary benchmark in this workspace because cloud credentials are not configured. Only the small `local*` SQLite-resolvable slice can execute end-to-end here.

## Latest runs

- Earlier "Spider2-Lite subset execution_accuracy 1.0" results were measured on the SQLite-resolvable slice only; for non-SQLite tasks, `check_exec_available` returned False and execution was skipped. These numbers are not representative of Spider2-Lite as a benchmark and should not be cited.
- BIRD Mini-Dev runs are pending (see `runs/bird_*`).

## Current capabilities

- SQLite execution with preflight repair and SQL normalization.
- CTE planner with general (schema- and intent-driven) pattern library for high-signal query classes; no task-id or instance-id dispatch.
- Execution-based verification and candidate ranking.
- Ablation chain A0–A4 implemented (`src/nl2sql/eval/ablation.py`); baseline suite B0–B9 implemented (`src/nl2sql/eval/baselines.py`).

## Known constraints

- Spider2-Lite Snowflake/BigQuery execution requires connectors and credentials that are not configured here.
- LLM-based candidate generation remains required for queries outside the pattern library.
- Full BIRD Mini-Dev ablation (A0–A4 × 500 tasks) and B0–B9 baseline suite have not yet been run in this workspace.

## Release verification (2026-02-09)

- Test suite: `363 passed` (`.venv/bin/python -m pytest -q`)
- Type check: `Success: no issues found in 63 source files` (`.venv/bin/python -m mypy src`)
- Lint check: `ruff check src tests` passes with no issues.
- CLI smoke check: `./bin/setup && ./bin/nl2sql --dataset canary --data-dir /tmp/nl2sql-test --limit 1 --provider none` completed successfully.
