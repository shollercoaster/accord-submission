"""Tests for hybrid schema linker."""

from unittest.mock import MagicMock

from nl2sql.schema_linker import SchemaLinkingResult, link_schema, _tfidf_link, _tokenize, _cosine_similarity
from nl2sql.schema_types import parse_ddl
from nl2sql.tools.schema import build_schema_index
from collections import Counter


def _make_index():
    schema_text = (
        "employees:\n  Columns: id, name, salary, dept_id\n"
        "departments:\n  Columns: id, dept_name, location\n"
        "projects:\n  Columns: id, title, budget\n"
    )
    return build_schema_index(schema_text)


class TestTokenize:
    def test_basic(self):
        tokens = _tokenize("Find the employee name")
        assert "find" in tokens
        assert "employee" in tokens
        assert "name" in tokens

    def test_single_chars_excluded(self):
        tokens = _tokenize("a b c hello")
        assert "a" not in tokens
        assert "hello" in tokens


class TestCosineSimilarity:
    def test_identical(self):
        a = Counter(["hello", "world"])
        assert _cosine_similarity(a, a) > 0.99

    def test_disjoint(self):
        a = Counter(["hello"])
        b = Counter(["world"])
        assert _cosine_similarity(a, b) == 0.0

    def test_empty(self):
        assert _cosine_similarity(Counter(), Counter(["hello"])) == 0.0


class TestTfidfLink:
    def test_finds_relevant_tables(self):
        idx = _make_index()
        result = _tfidf_link("what is the employee name", idx)
        assert "employees" in result.required_tables

    def test_returns_columns(self):
        idx = _make_index()
        result = _tfidf_link("employee salary", idx)
        assert any("salary" in c for c in result.required_columns)


class TestLinkSchema:
    def test_without_llm_uses_tfidf(self):
        idx = _make_index()
        result = link_schema("employee name", idx)
        assert isinstance(result, SchemaLinkingResult)
        assert len(result.required_tables) > 0

    def test_with_llm_unions_results(self):
        idx = _make_index()
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "required_tables": ["employees"],
            "optional_tables": [],
            "required_columns": ["employees.name"],
            "value_mentions": [],
            "confidence": 0.9,
        }
        result = link_schema("employee name", idx, llm=mock_llm)
        assert "employees" in result.required_tables
        assert result.confidence >= 0.9

    def test_llm_failure_falls_back_to_tfidf(self):
        idx = _make_index()
        mock_llm = MagicMock()
        mock_llm.complete_json.side_effect = Exception("API error")
        result = link_schema("employee name", idx, llm=mock_llm)
        assert isinstance(result, SchemaLinkingResult)
        assert len(result.required_tables) > 0

    def test_confidence_capped(self):
        idx = _make_index()
        result = link_schema("employee name", idx)
        assert result.confidence <= 1.0

    def test_filters_llm_output_to_known_schema(self):
        idx = _make_index()
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "required_tables": ["employees", "ghost_table"],
            "optional_tables": ["projects", "phantom_table"],
            "required_columns": [
                "employees.name",
                "employees.salary",
                "ghost_table.name",
                "ghost_table.missing",
            ],
            "value_mentions": ["alpha"],
            "confidence": 0.9,
        }

        result = link_schema("employee name", idx, llm=mock_llm)

        assert "ghost_table" not in result.required_tables
        assert "phantom_table" not in result.optional_tables
        assert "ghost_table.name" not in result.required_columns
        assert "ghost_table.missing" not in result.required_columns
        assert "employees" in result.required_tables
        assert "employees.name" in result.required_columns

    def test_filters_llm_output_case_insensitively(self):
        idx = build_schema_index(
            "Employees:\n  Columns: Id, UserName, Salary\n"
        )
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "required_tables": ["employees"],
            "optional_tables": [],
            "required_columns": ["employees.username"],
            "value_mentions": [],
            "confidence": 0.9,
        }

        result = link_schema("employee username", idx, llm=mock_llm)

        assert "Employees" in result.required_tables
        assert "Employees.UserName" in result.required_columns

    def test_external_knowledge_passed_into_llm_prompt(self):
        """External knowledge (BIRD evidence) must be visible in the linker prompt."""
        idx = build_schema_index(
            "yearmonth:\n  Columns: CustomerID, Date, Consumption\n"
            "transactions_1k:\n  Columns: TransactionID, Date, Amount, Price\n"
        )
        captured = {}
        mock_llm = MagicMock()

        def fake_complete_json(prompt):
            captured["prompt"] = prompt
            return {
                "required_tables": ["yearmonth"],
                "optional_tables": [],
                "required_columns": ["yearmonth.Consumption"],
                "value_mentions": [],
                "confidence": 0.9,
            }

        mock_llm.complete_json.side_effect = fake_complete_json

        result = link_schema(
            "What was the average monthly consumption for 2013?",
            idx,
            llm=mock_llm,
            external_knowledge=(
                "Average Monthly consumption = AVG(Consumption) / 12; "
                "The first 4 strings of the Date values in the yearmonth table can represent year."
            ),
        )

        assert "External knowledge" in captured["prompt"]
        assert "yearmonth" in captured["prompt"]
        assert "Disambiguation rule" in captured["prompt"]
        assert "yearmonth" in result.required_tables

    def test_tfidf_uses_external_knowledge_when_no_llm(self):
        """Without an LLM, knowledge text should still steer TF-IDF table choice."""
        idx = build_schema_index(
            "yearmonth:\n  Columns: CustomerID, Date, Consumption\n"
            "transactions_1k:\n  Columns: TransactionID, Date, Amount, Price\n"
        )
        # Bare question with no shared tokens with either table should be
        # disambiguated by the knowledge mentioning yearmonth/Consumption.
        result = link_schema(
            "How much was used in 2013?",
            idx,
            external_knowledge=(
                "Average Monthly consumption = AVG(Consumption) / 12; "
                "Year 2013 can be presented as Between 201301 And 201312; "
                "the yearmonth table represents monthly consumption."
            ),
        )
        assert "yearmonth" in result.required_tables

    def test_infers_join_paths_from_schema_graph(self):
        idx = build_schema_index(
            "employees:\n  Columns: id, dept_id, name\n"
            "departments:\n  Columns: id, dept_name\n"
        )
        schema_graph = parse_ddl(
            """
            CREATE TABLE employees (
                id INTEGER PRIMARY KEY,
                dept_id INTEGER,
                name TEXT,
                FOREIGN KEY(dept_id) REFERENCES departments(id)
            );
            CREATE TABLE departments (
                id INTEGER PRIMARY KEY,
                dept_name TEXT
            );
            """
        )
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "required_tables": ["employees", "departments"],
            "optional_tables": [],
            "required_columns": ["employees.name", "departments.dept_name"],
            "value_mentions": [],
            "confidence": 0.9,
        }

        result = link_schema("employee department names", idx, schema_graph=schema_graph, llm=mock_llm)

        assert "employees.dept_id -> departments.id" in result.join_paths
