from nl2sql.config import Config
from nl2sql.contracts import Task
from nl2sql.eval.ablation import ABLATION_VARIANTS, run_ablation_suite


def test_run_ablation_suite_covers_all_variants(monkeypatch, sample_db):
    task = Task(
        task_id="1",
        question="list items",
        db_id="sample",
        dialect="sqlite",
        db_path=sample_db,
        gold_sql="SELECT name FROM items",
        meta={"schema_text": "items(id, name)"},
    )

    calls = []

    def fake_evaluate(tasks, cfg, variant, **kwargs):
        calls.append(variant)
        return [], {"variant": variant, "execution_accuracy": 0.0}

    import nl2sql.eval.ablation as ablation_module
    monkeypatch.setattr(ablation_module, "evaluate_ablation_variant", fake_evaluate)

    results = run_ablation_suite([task], Config(max_candidates=4, max_rounds=2))

    assert list(results.keys()) == list(ABLATION_VARIANTS)
    assert calls == list(ABLATION_VARIANTS)
