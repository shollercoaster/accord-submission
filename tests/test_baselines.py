from nl2sql.config import Config
from nl2sql.eval.baselines import BASELINE_VARIANTS, run_baseline_suite


def test_run_baseline_suite_covers_all_variants(monkeypatch, sample_db):
    calls = []

    task = type('TaskObj', (), {
        'task_id': '1',
        'question': 'list items',
        'db_id': 'sample',
        'dialect': 'sqlite',
        'db_path': sample_db,
        'gold_sql': 'SELECT name FROM items',
        'meta': {},
    })()

    def fake_evaluate(tasks, cfg, variant, **kwargs):
        calls.append((variant, len(list(tasks)), cfg.max_candidates))
        return [], {'execution_accuracy': 1.0}

    import nl2sql.eval.baselines as baselines_module
    monkeypatch.setattr(baselines_module, 'evaluate_baseline_variant', fake_evaluate)

    results = run_baseline_suite([task], Config(max_candidates=4, max_rounds=2))

    assert tuple(results.keys()) == BASELINE_VARIANTS
    assert [variant for variant, _count, _budget in calls] == list(BASELINE_VARIANTS)
