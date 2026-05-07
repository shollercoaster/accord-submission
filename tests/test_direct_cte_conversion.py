from nl2sql.contracts import Evidence, Task
from nl2sql.cte_planner import build_cte_accord
from nl2sql.schema_types import Column, ForeignKey, SQLType, SchemaGraph, Table


class _NoOutlineLLM:
    def complete_json(self, prompt: str):
        raise AssertionError(prompt)


def _schema() -> SchemaGraph:
    schema = SchemaGraph()

    orders = Table(name='orders')
    orders.columns = {
        'id': Column(name='id', sql_type=SQLType.INTEGER, type_raw='INTEGER', is_primary_key=True),
        'customer_id': Column(name='customer_id', sql_type=SQLType.INTEGER, type_raw='INTEGER'),
        'amount': Column(name='amount', sql_type=SQLType.FLOAT, type_raw='FLOAT'),
    }
    orders.primary_key = ['id']
    schema.add_table(orders)

    customers = Table(name='customers')
    customers.columns = {
        'id': Column(name='id', sql_type=SQLType.INTEGER, type_raw='INTEGER', is_primary_key=True),
        'name': Column(name='name', sql_type=SQLType.STRING, type_raw='TEXT'),
    }
    customers.primary_key = ['id']
    schema.add_table(customers)

    schema.add_foreign_key(ForeignKey(from_table='orders', from_columns=('customer_id',), to_table='customers', to_columns=('id',)))
    return schema


def test_build_cte_accord_uses_direct_sql_when_convertible(monkeypatch):
    task = Task(
        task_id='1',
        question='Which customers spent more than 100 total?',
        db_id='sample',
        dialect='sqlite',
        meta={},
    )
    evidence = Evidence(
        tables=['orders', 'customers'],
        columns=['orders.customer_id', 'orders.amount', 'customers.id', 'customers.name'],
    )

    import nl2sql.cte_planner as cte_planner_module
    monkeypatch.setattr(
        cte_planner_module,
        'generate_cte_sql_direct',
        lambda *args, **kwargs: (
            'WITH customer_totals AS ('
            'SELECT orders.customer_id AS customer_id, SUM(orders.amount) AS total_amount '
            'FROM orders GROUP BY orders.customer_id'
            ') '
            'SELECT customers.name AS name, customer_totals.total_amount AS total_amount '
            'FROM customer_totals '
            'INNER JOIN customers ON customer_totals.customer_id = customers.id '
            'WHERE customer_totals.total_amount > 100'
        ),
    )
    monkeypatch.setattr(cte_planner_module, 'plan_query_outline', lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('outline fallback should not run')))

    spec = build_cte_accord(
        task,
        evidence,
        'orders(id, customer_id, amount)\ncustomers(id, name)',
        _schema(),
        llm=_NoOutlineLLM(),
    )

    assert spec is not None
    assert [cte.name for cte in spec.ctes] == ['customer_totals']
    assert spec.from_tables == ['customer_totals']
    assert spec.joins[0].table == 'customers'
    assert spec.where[0].column == 'customer_totals.total_amount'
