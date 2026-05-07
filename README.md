# nl2sql

Natural language to SQL with a structured Spec pipeline, multi-candidate generation, and execution-based verification.

## What it does

- Converts questions into a structured Spec, then generates SQL candidates from that Spec.
- Uses a CTE planner for complex queries and a small pattern library for high-signal cases.
- Normalizes and executes SQL to verify correctness and rank candidates.

## Quickstart

```bash
./bin/setup
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env` (or choose another provider explicitly) and run a small evaluation:

```bash
./bin/nl2sql --dataset spider2_lite --data-dir data/spider2_lite --limit 10
```

Provider notes:
- Default provider is `openai`, so `OPENAI_API_KEY` is required unless you pass `--provider`.
- To auto-select from available keys, use `--provider auto`.
- To force Anthropic, use `--provider anthropic`.

## Running evaluations

```bash
# Spider 1.0
./bin/nl2sql --dataset spider --data-dir data/spider --limit 10

# Spider 2.0-Lite (SQLite)
./bin/nl2sql --dataset spider2_lite --data-dir data/spider2_lite --limit 10

# BIRD Mini-Dev
./bin/nl2sql --dataset bird_minidev --data-dir data/bird_minidev --limit 10
```

## Where runs live

By default, structured logs go to `logs/nl2sql.log` (override with `--log-path` or `NL2SQL_LOG_PATH`).

For ad-hoc benchmark output capture, redirect CLI output to `runs/`:

```bash
./bin/nl2sql --dataset spider2_lite --data-dir data/spider2_lite --limit 10 > runs/my_run.txt 2>&1
```

## Documentation

- `docs/overview.md` - system architecture, CTE planner, and loopbacks
- `docs/agent-architecture.md` - agent-by-agent orchestration flow and handoffs
- `docs/setup.md` - environment setup and runtime configuration
- `docs/benchmarks.md` - benchmark coverage and evaluation workflow
- `docs/status.md` - current benchmark status and latest results
- `docs/archive/` - historical planning and legacy notes

## Dataset notes

- Spider2-Lite in this repo currently has 547 tasks; 256 have gold SQL.
- Non-sqlite datasets require connector configuration and credentials.

## Project layout

```
nl2sql/
├── bin/                 # CLI and setup scripts
├── data/                # Benchmarks (gitignored)
├── docs/                # Documentation
├── runs/                # Run logs and evaluation outputs
├── src/nl2sql/           # Core system
└── tests/               # Test suite
```
