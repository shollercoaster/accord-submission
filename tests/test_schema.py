from nl2sql.tools.schema import build_schema_index, load_schema_sqlite, search_schema


def test_build_schema_index_lines():
    schema = """items:
  Columns: id, name, value
"""
    index = build_schema_index(schema)
    assert "items" in index.tables
    assert "name" in index.tables["items"]


def test_build_schema_index_ddl():
    schema = """
    CREATE TABLE users (
        user_id INTEGER,
        email TEXT
    );
    """
    index = build_schema_index(schema)
    assert "users" in index.tables
    assert "email" in index.tables["users"]


def test_search_schema():
    schema = """orders:
  Columns: order_id, customer_id, amount
customers:
  Columns: customer_id, name
"""
    index = build_schema_index(schema)
    hits = search_schema(index, "customer name")
    assert "customers" in hits


def test_load_schema_sqlite(sample_db):
    schema = load_schema_sqlite(sample_db)
    assert "items" in schema
    assert "name" in schema
