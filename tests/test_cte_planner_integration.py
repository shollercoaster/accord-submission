from nl2sql.contracts import Evidence, Task
from nl2sql.cte_planner import build_cte_accord
from nl2sql.schema_types import Column, ForeignKey, SQLType, SchemaGraph, Table


def _schema() -> SchemaGraph:
    schema = SchemaGraph()

    orders = Table(name="orders")
    orders.columns = {
        "id": Column(name="id", sql_type=SQLType.INTEGER, type_raw="INTEGER", is_primary_key=True),
        "customer_id": Column(name="customer_id", sql_type=SQLType.INTEGER, type_raw="INTEGER"),
        "amount": Column(name="amount", sql_type=SQLType.FLOAT, type_raw="FLOAT"),
    }
    orders.primary_key = ["id"]
    schema.add_table(orders)

    customers = Table(name="customers")
    customers.columns = {
        "id": Column(name="id", sql_type=SQLType.INTEGER, type_raw="INTEGER", is_primary_key=True),
        "name": Column(name="name", sql_type=SQLType.STRING, type_raw="TEXT"),
    }
    customers.primary_key = ["id"]
    schema.add_table(customers)

    schema.add_foreign_key(
        ForeignKey(
            from_table="orders",
            from_columns=("customer_id",),
            to_table="customers",
            to_columns=("id",),
        )
    )
    return schema


class _StubLLM:
    def __init__(self, payloads):
        self._payloads = list(payloads)

    def complete_json(self, prompt: str):
        assert self._payloads, prompt
        return self._payloads.pop(0)


def test_build_cte_accord_returns_validated_spec():
    task = Task(
        task_id="1",
        question="Which customers spent more than 100 total?",
        db_id="sample",
        dialect="sqlite",
    )
    evidence = Evidence(
        tables=["orders", "customers"],
        columns=["orders.customer_id", "orders.amount", "customers.id", "customers.name"],
    )
    llm = _StubLLM([
        {
            "reasoning": "direct path not convertible to a structured accord",
            "sql": "",
        },
        {
            "needs_ctes": True,
            "reasoning": "aggregate per customer first, then join names",
            "ctes": [
                {
                    "name": "customer_totals",
                    "purpose": "sum spend per customer",
                    "tables": ["orders"],
                    "depends_on": [],
                    "output_hint": "customer_id, total_amount",
                }
            ],
            "final_purpose": "return customer names above threshold",
            "final_tables": ["customer_totals", "customers"],
        },
        {
            "intent_summary": "sum spend per customer",
            "select": [
                {"column": "orders.customer_id", "aggregation": None, "alias": "customer_id"},
                {"column": "orders.amount", "aggregation": "SUM", "alias": "total_amount"},
            ],
            "from_tables": ["orders"],
            "joins": [],
            "where": [],
            "group_by": ["orders.customer_id"],
            "having": [],
            "order_by": [],
            "limit": None,
            "distinct": False,
        },
        {
            "intent_summary": "return names above threshold",
            "select": [
                {"column": "customers.name", "aggregation": None, "alias": "name"},
                {"column": "customer_totals.total_amount", "aggregation": None, "alias": "total_amount"},
            ],
            "from_tables": ["customer_totals"],
            "joins": [
                {
                    "table": "customers",
                    "join_type": "INNER",
                    "on_left": "customer_totals.customer_id",
                    "on_right": "customers.id",
                }
            ],
            "where": [
                {"column": "customer_totals.total_amount", "op": ">", "value": "100", "value_type": "literal"}
            ],
            "group_by": [],
            "having": [],
            "order_by": [],
            "limit": None,
            "distinct": False,
        },
    ])

    spec = build_cte_accord(
        task,
        evidence,
        "orders(id, customer_id, amount)\ncustomers(id, name)",
        _schema(),
        llm=llm,
    )

    assert spec is not None
    assert spec.ctes
    assert spec.from_tables == ["customer_totals"]
    assert spec.joins[0].table == "customers"
