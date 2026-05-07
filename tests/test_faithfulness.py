import json

from nl2sql.contracts import Candidate, Decision, SelectExpr, Solution, Spec, Task
from nl2sql.eval.faithfulness import build_adjudication_records, compute_faithfulness_metrics, load_faithfulness_labels


def test_build_adjudication_records_includes_accord_details(tmp_path):
    task = Task(task_id='1', question='list item names', db_id='sample', dialect='sqlite', gold_sql='SELECT name FROM items')
    solution = Solution(
        task_id='1',
        candidate=Candidate(candidate_id='c1', sql='SELECT name FROM items'),
        decision=Decision(final_candidate_id='c1', confidence=0.9, stop_reason='done'),
        spec=Spec(
            select=[SelectExpr(column='items.name', alias='name')],
            from_tables=['items'],
            assumptions=['items.name is the display field'],
            intent_summary='return item names',
        ),
    )

    records = build_adjudication_records([task], [solution])

    assert records[0]['task_id'] == '1'
    assert records[0]['accord']['intent_summary'] == 'return item names'
    assert records[0]['accord']['assumptions'] == ['items.name is the display field']


def test_compute_faithfulness_metrics_uses_labels_and_sql_outcomes(tmp_path):
    label_path = tmp_path / 'labels.jsonl'
    label_path.write_text(json.dumps({'task_id': '1', 'accord_faithful': True}) + '\n' + json.dumps({'task_id': '2', 'accord_faithful': False}) + '\n')

    labels = load_faithfulness_labels(label_path)
    tasks = [
        Task(task_id='1', question='q1', db_id='sample', dialect='sqlite', gold_sql='SELECT 1'),
        Task(task_id='2', question='q2', db_id='sample', dialect='sqlite', gold_sql='SELECT 2'),
    ]
    solutions = [
        Solution(
            task_id='1',
            candidate=Candidate(candidate_id='c1', sql='SELECT wrong'),
            decision=Decision(final_candidate_id='c1', confidence=0.4, stop_reason='done'),
            spec=Spec(select=[SelectExpr(column='items.id')], from_tables=['items']),
        ),
        Solution(
            task_id='2',
            candidate=Candidate(candidate_id='c1', sql='SELECT 2'),
            decision=Decision(final_candidate_id='c1', confidence=0.8, stop_reason='done'),
            spec=Spec(select=[SelectExpr(column='items.id')], from_tables=['items']),
        ),
    ]
    execution_flags = {'1': False, '2': True}

    metrics = compute_faithfulness_metrics(tasks, solutions, labels, execution_flags=execution_flags)

    assert metrics['accord_validity_rate'] == 1.0
    assert metrics['accord_faithfulness_rate'] == 0.5
    assert metrics['accord_faithful_but_sql_wrong_rate'] == 1.0
    assert metrics['faithfulness_labeled_cases'] == 2
