from nl2sql.dialect_guidance import get_dialect_guidance


class TestDialectGuidance:
    def test_sqlite_guidance(self):
        g = get_dialect_guidance("sqlite")
        assert "SQLite" in g
        assert "julianday" in g

    def test_sqlite_case_insensitive(self):
        g = get_dialect_guidance("SQLite")
        assert "SQLite" in g

    def test_duckdb_guidance(self):
        g = get_dialect_guidance("duckdb")
        assert "DuckDB" in g

    def test_postgres_guidance(self):
        g = get_dialect_guidance("postgres")
        assert "PostgreSQL" in g

    def test_mysql_guidance(self):
        g = get_dialect_guidance("mysql")
        assert "MySQL" in g

    def test_unknown_dialect(self):
        g = get_dialect_guidance("oracle")
        assert "portable" in g.lower()

    def test_empty_dialect(self):
        g = get_dialect_guidance("")
        assert "portable" in g.lower()

    def test_none_dialect(self):
        g = get_dialect_guidance(None)
        assert "portable" in g.lower()
