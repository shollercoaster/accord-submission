# Benchmarks and Evaluation

This repository supports multiple text-to-SQL benchmarks and paper-aligned experiment modes via a single CLI entrypoint.

## Supported datasets

- Spider 1.0
- Spider2-Lite (SQLite local subset)
- BIRD Mini-Dev
- Canary (smoke tests)

## Spider2-Lite snapshot

- Total tasks: 547
- Tasks with gold SQL: 256
- Gold SQL location: `data/spider2_lite/gold_sql/`

## Running evaluations

```bash
uv run ./bin/nl2sql --dataset spider2_lite --data-dir data/spider2_lite --limit 10
```

Capture logs to the runs folder:

```bash
uv run ./bin/nl2sql --dataset spider2_lite --data-dir data/spider2_lite --limit 10 > runs/run_10.txt 2>&1
```

Run the paper ablation chain:

```bash
uv run ./bin/nl2sql --dataset bird_minidev --data-dir data/bird_minidev --experiment ablation
```

Run the in-repo B0-B9 baseline suite:

```bash
uv run ./bin/nl2sql --dataset spider2_lite --data-dir data/spider2_lite --experiment baselines
```

## Metrics

- `execution_accuracy`: fraction of tasks where predicted SQL matches gold output.
- `test_suite_accuracy`: official Spider test-suite execution accuracy when the distilled Spider test-suite databases are present and the official evaluator is available.
- `clause_fidelity`: clause-level agreement against gold SQL.
- `repair_preservation_rate`: fraction of successful repair improvements that preserved the accord rather than rebuilding it.
- `accord_validity_rate`: fraction of tasks that produced a validated accord.
- `accord_faithfulness_rate`: fraction of adjudicated tasks whose accord was labeled faithful.
- `accord_faithful_but_sql_wrong_rate`: among faithful accords, fraction whose SQL realization was still wrong.
- Execution relies on dataset connectors; missing credentials will skip execution.

## Notes

- SQLite evaluations run locally and include preflight and normalization steps.
- Spider test-suite accuracy is computed through the official `test-suite-sql-eval` evaluator. The repo can auto-fetch the evaluator, but true TS still requires the distilled Spider test-suite databases alongside the Spider DB folders.
- Faithfulness metrics are label-driven by design. Use `--write-adjudication <path>` to emit adjudication records, then rerun with `--faithfulness-labels <path>` once those records have been labeled.
- `--experiment baselines` runs the paper’s B0-B9 comparison suite with fixed-budget in-repo baseline protocols.
- For non-sqlite datasets, ensure connector configuration in `docs/setup.md`.
- Current progress is summarized in `docs/status.md`.
