"""Tests for the example bank and few-shot retrieval."""

import json
from pathlib import Path

from nl2sql.example_bank import (
    Example,
    ExampleBank,
    build_example_bank,
    format_examples_for_prompt,
    retrieve_examples,
)


def _write_examples(tmp_path, examples):
    path = tmp_path / "examples.json"
    path.write_text(json.dumps(examples))
    return path


class TestBuildExampleBank:
    def test_loads_valid_json(self, tmp_path):
        path = _write_examples(tmp_path, [
            {"question": "How many?", "sql": "SELECT COUNT(*) FROM t"},
            {"question": "List all", "sql": "SELECT * FROM t"},
        ])
        bank = build_example_bank(path)
        assert len(bank.examples) == 2

    def test_skips_invalid_entries(self, tmp_path):
        path = _write_examples(tmp_path, [
            {"question": "Good", "sql": "SELECT 1"},
            {"question": "", "sql": ""},  # Empty, should skip
            "not a dict",  # Should skip
        ])
        bank = build_example_bank(path)
        assert len(bank.examples) == 1

    def test_missing_file(self, tmp_path):
        bank = build_example_bank(tmp_path / "nonexistent.json")
        assert len(bank.examples) == 0

    def test_loads_tables_used(self, tmp_path):
        path = _write_examples(tmp_path, [
            {"question": "Q", "sql": "S", "tables_used": ["a", "b"]},
        ])
        bank = build_example_bank(path)
        assert bank.examples[0].tables_used == ["a", "b"]


class TestRetrieveExamples:
    def test_retrieves_similar(self, tmp_path):
        path = _write_examples(tmp_path, [
            {"question": "How many employees are there?", "sql": "SELECT COUNT(*) FROM employees", "tables_used": ["employees"]},
            {"question": "List all products", "sql": "SELECT * FROM products", "tables_used": ["products"]},
            {"question": "What is the average salary of employees?", "sql": "SELECT AVG(salary) FROM employees", "tables_used": ["employees"]},
        ])
        bank = build_example_bank(path)
        results = retrieve_examples(bank, "count of employees", k=2)
        assert len(results) <= 2
        # Should prefer employee-related examples
        questions = [r.question for r in results]
        assert any("employee" in q.lower() for q in questions)

    def test_empty_bank(self):
        bank = ExampleBank()
        results = retrieve_examples(bank, "any question")
        assert results == []

    def test_table_overlap_boosts(self, tmp_path):
        path = _write_examples(tmp_path, [
            {"question": "Something about X", "sql": "SELECT * FROM x", "tables_used": ["employees"]},
            {"question": "Something about Y", "sql": "SELECT * FROM y", "tables_used": ["products"]},
        ])
        bank = build_example_bank(path)
        results = retrieve_examples(bank, "Something about", linked_tables=["employees"], k=1)
        assert len(results) == 1
        assert results[0].tables_used == ["employees"]

    def test_k_limits_results(self, tmp_path):
        examples = [{"question": f"Q{i}", "sql": f"S{i}"} for i in range(10)]
        path = _write_examples(tmp_path, examples)
        bank = build_example_bank(path)
        results = retrieve_examples(bank, "Q1", k=3)
        assert len(results) <= 3


class TestFormatExamples:
    def test_formats_examples(self):
        examples = [
            Example(question="How many?", sql="SELECT COUNT(*) FROM t", sql_skeleton="SELECT COUNT(*) FROM _"),
        ]
        text = format_examples_for_prompt(examples)
        assert "Example 1:" in text
        assert "Pattern SQL: SELECT COUNT(*) FROM _" in text

    def test_empty(self):
        assert format_examples_for_prompt([]) == ""

    def test_max_examples(self):
        examples = [Example(question=f"Q{i}", sql=f"S{i}", sql_skeleton=f"PATTERN {i}") for i in range(5)]
        text = format_examples_for_prompt(examples, max_examples=2)
        assert "Example 1:" in text
        assert "Example 2:" in text
        assert "Example 3:" not in text

    def test_uses_skeleton_when_available(self):
        examples = [
            Example(
                question="How many singers are there?",
                sql="SELECT COUNT(*) FROM singer",
                sql_skeleton="SELECT COUNT(*) FROM _",
            )
        ]
        text = format_examples_for_prompt(examples)
        assert "SELECT COUNT(*) FROM _" in text
        assert "SELECT COUNT(*) FROM singer" not in text
        assert "How many singers are there?" not in text

    def test_examples_without_skeleton_are_omitted_from_prompt(self):
        examples = [
            Example(
                question="How many singers are there?",
                sql="SELECT COUNT(*) FROM singer",
            )
        ]
        text = format_examples_for_prompt(examples)
        assert text == ""


class TestSeedExamplesFile:
    def test_seed_file_loads(self):
        """The seed examples file should be loadable."""
        seed_path = Path(__file__).parent.parent / "data" / "examples" / "seed_examples.json"
        if seed_path.exists():
            bank = build_example_bank(seed_path)
            assert len(bank.examples) > 0
