"""Tests for schema_types DDL parser."""

from nl2sql.schema_types import (
    parse_ddl,
    parse_create_table,
    parse_sql_type,
    SQLType,
)


def test_parse_sql_type():
    assert parse_sql_type("INT") == SQLType.INTEGER
    assert parse_sql_type("VARCHAR(100)") == SQLType.STRING
    assert parse_sql_type("DECIMAL(10,2)") == SQLType.FLOAT
    assert parse_sql_type("timestamp") == SQLType.DATETIME
    assert parse_sql_type("BOOLEAN") == SQLType.BOOLEAN
    assert parse_sql_type("unknown_type") == SQLType.UNKNOWN


def test_parse_simple_table():
    ddl = """
    CREATE TABLE singer (
        singer_id INT PRIMARY KEY,
        name VARCHAR(100) NOT NULL,
        country VARCHAR(50)
    )
    """
    table, fks = parse_create_table(ddl)
    
    assert table.name == "singer"
    assert len(table.columns) == 3
    assert table.primary_key == ["singer_id"]
    assert table.columns["singer_id"].sql_type == SQLType.INTEGER
    assert table.columns["singer_id"].is_primary_key
    assert table.columns["name"].nullable is False
    assert table.columns["country"].nullable is True
    assert len(fks) == 0


def test_parse_table_with_inline_fk():
    ddl = """
    CREATE TABLE concert (
        concert_id INT PRIMARY KEY,
        singer_id INT REFERENCES singer(singer_id),
        venue VARCHAR(100)
    )
    """
    table, fks = parse_create_table(ddl)
    
    assert table.name == "concert"
    assert len(fks) == 1
    assert fks[0].from_table == "concert"
    assert fks[0].from_column == "singer_id"
    assert fks[0].to_table == "singer"
    assert fks[0].to_column == "singer_id"


def test_parse_table_with_table_level_fk():
    ddl = """
    CREATE TABLE concert (
        concert_id INT,
        singer_id INT,
        venue VARCHAR(100),
        PRIMARY KEY (concert_id),
        FOREIGN KEY (singer_id) REFERENCES singer(singer_id)
    )
    """
    table, fks = parse_create_table(ddl)
    
    assert table.name == "concert"
    assert table.primary_key == ["concert_id"]
    assert len(fks) == 1
    assert fks[0].from_column == "singer_id"
    assert fks[0].to_table == "singer"


def test_parse_multiple_tables():
    ddl = """
    CREATE TABLE singer (
        singer_id INT PRIMARY KEY,
        name VARCHAR(100)
    );
    
    CREATE TABLE stadium (
        stadium_id INT PRIMARY KEY,
        name VARCHAR(100),
        capacity INT
    );
    
    CREATE TABLE concert (
        concert_id INT PRIMARY KEY,
        singer_id INT REFERENCES singer(singer_id),
        stadium_id INT REFERENCES stadium(stadium_id),
        year INT
    );
    """
    schema = parse_ddl(ddl)
    
    assert len(schema.tables) == 3
    assert "singer" in schema.tables
    assert "stadium" in schema.tables
    assert "concert" in schema.tables
    assert len(schema.foreign_keys) == 2


def test_schema_graph_find_join_path():
    ddl = """
    CREATE TABLE singer (singer_id INT PRIMARY KEY);
    CREATE TABLE stadium (stadium_id INT PRIMARY KEY);
    CREATE TABLE concert (
        concert_id INT PRIMARY KEY,
        singer_id INT REFERENCES singer(singer_id),
        stadium_id INT REFERENCES stadium(stadium_id)
    );
    """
    schema = parse_ddl(ddl)
    
    # Direct path: singer -> concert
    path = schema.find_join_path("singer", "concert")
    assert path is not None
    assert len(path) == 1
    
    # Two-hop path: singer -> concert -> stadium
    path = schema.find_join_path("singer", "stadium")
    assert path is not None
    assert len(path) == 2
    
    # Self path
    path = schema.find_join_path("singer", "singer")
    assert path == []


def test_schema_graph_is_primary_key():
    ddl = """
    CREATE TABLE singer (
        singer_id INT PRIMARY KEY,
        name VARCHAR(100)
    );
    """
    schema = parse_ddl(ddl)
    
    assert schema.is_primary_key("singer", "singer_id")
    assert not schema.is_primary_key("singer", "name")


def test_schema_graph_get_column_type():
    ddl = """
    CREATE TABLE orders (
        order_id INT PRIMARY KEY,
        order_date DATE,
        amount DECIMAL(10,2)
    );
    """
    schema = parse_ddl(ddl)
    
    assert schema.get_column_type("orders", "order_id") == SQLType.INTEGER
    assert schema.get_column_type("orders", "order_date") == SQLType.DATE
    assert schema.get_column_type("orders", "amount") == SQLType.FLOAT


def test_tables_connected():
    ddl = """
    CREATE TABLE a (id INT PRIMARY KEY);
    CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a(id));
    CREATE TABLE c (id INT PRIMARY KEY);
    """
    schema = parse_ddl(ddl)
    
    assert schema.tables_connected("a", "b")
    assert schema.tables_connected("b", "a")  # bidirectional
    assert not schema.tables_connected("a", "c")


def test_composite_foreign_key():
    ddl = """
    CREATE TABLE order_items (
        order_id INT,
        product_id INT,
        quantity INT,
        PRIMARY KEY (order_id, product_id),
        FOREIGN KEY (order_id, product_id) REFERENCES order_products(order_id, product_id)
    );
    CREATE TABLE order_products (
        order_id INT,
        product_id INT,
        PRIMARY KEY (order_id, product_id)
    );
    """
    schema = parse_ddl(ddl)
    
    assert len(schema.foreign_keys) == 1
    fk = schema.foreign_keys[0]
    assert fk.is_composite
    assert fk.from_columns == ("order_id", "product_id")
    assert fk.to_columns == ("order_id", "product_id")
    assert fk.from_table == "order_items"
    assert fk.to_table == "order_products"
    # Convenience properties still work
    assert fk.from_column == "order_id"
    assert fk.to_column == "order_id"


def test_quoted_identifiers():
    # Test simple quoted identifiers
    ddl = '''
    CREATE TABLE "MyTable" (
        "ColumnID" INT PRIMARY KEY,
        `weirdname` VARCHAR(100)
    );
    '''
    table, _ = parse_create_table(ddl)
    assert table.name == "MyTable"
    assert "ColumnID" in table.columns
    assert "weirdname" in table.columns


def test_identifiers_with_spaces():
    # Test quoted identifiers with spaces
    ddl = '''
    CREATE TABLE "My Table" (
        "Column ID" INT PRIMARY KEY,
        "User Name" VARCHAR(100),
        [Order Date] DATE
    );
    '''
    table, _ = parse_create_table(ddl)
    assert table.name == "My Table"
    assert "Column ID" in table.columns
    assert "User Name" in table.columns
    assert "Order Date" in table.columns
