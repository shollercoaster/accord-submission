"""Tests for evidence enforcement inside the grounding agent.

These tests use synthetic schemas (``orders``, ``events``, ``monthly_stats``,
``shops``) that have no relationship to BIRD or Spider. The behaviour under
test is the *general mechanism* for promoting evidence-named tables into the
grounded set, regardless of what the schema linker initially returned.
"""
from __future__ import annotations

from unittest.mock import MagicMock

from nl2sql.agents.grounding import ground_schema
from nl2sql.contracts import Task
from nl2sql.tools.schema import build_schema_index


def _index() -> "object":
    return build_schema_index(
        "orders:\n  Columns: id, customer_email, total_price, placed_at\n"
        "events:\n  Columns: id, event_type, occurred_at, payload\n"
        "monthly_stats:\n  Columns: month, total_count, average_value\n"
        "shops:\n  Columns: id, name, country_code\n"
    )


def _task(meta: dict | None = None) -> Task:
    return Task(
        task_id="t1",
        question="how many monthly aggregates were recorded?",
        db_id="synthetic",
        dialect="sqlite",
        db_path=None,
        meta=meta or {},
    )


class TestEvidenceTableEnforcement:
    def test_evidence_named_table_added_when_linker_missed_it(self):
        idx = _index()
        # LLM linker insists on ``orders`` only; evidence says use ``events``.
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "required_tables": ["orders"],
            "optional_tables": [],
            "required_columns": ["orders.total_price"],
            "value_mentions": [],
            "confidence": 0.9,
        }
        task = _task(
            meta={
                "external_knowledge": (
                    "use the events table for monthly aggregates"
                ),
            }
        )
        evidence = ground_schema(task, idx, llm=mock_llm)
        assert "events" in evidence.tables

    def test_evidence_table_takes_priority_in_order(self):
        idx = _index()
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "required_tables": ["orders"],
            "optional_tables": [],
            "required_columns": [],
            "value_mentions": [],
            "confidence": 0.9,
        }
        task = _task(
            meta={
                "external_knowledge": (
                    "the monthly_stats table holds the per-month rollups"
                ),
            }
        )
        evidence = ground_schema(task, idx, llm=mock_llm)
        # monthly_stats must come before any non-evidence table.
        assert "monthly_stats" in evidence.tables
        assert evidence.tables.index("monthly_stats") < evidence.tables.index("orders")

    def test_no_evidence_leaves_linker_choice_intact(self):
        idx = _index()
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "required_tables": ["orders"],
            "optional_tables": [],
            "required_columns": [],
            "value_mentions": [],
            "confidence": 0.9,
        }
        task = _task()  # no meta knowledge
        evidence = ground_schema(task, idx, llm=mock_llm)
        assert "orders" in evidence.tables

    def test_evidence_alias_field_supported(self):
        idx = _index()
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "required_tables": ["orders"],
            "optional_tables": [],
            "required_columns": [],
            "value_mentions": [],
            "confidence": 0.9,
        }
        # BIRD ships the field under either ``external_knowledge`` or
        # ``evidence``; both must work.
        task = _task(meta={"evidence": "use the events table"})
        evidence = ground_schema(task, idx, llm=mock_llm)
        assert "events" in evidence.tables


class TestEvidenceValueMappingNotes:
    def test_value_mapping_extracted_into_evidence_notes(self):
        idx = _index()
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "required_tables": ["shops"],
            "optional_tables": [],
            "required_columns": ["shops.country_code"],
            "value_mentions": [],
            "confidence": 0.9,
        }
        task = _task(
            meta={
                "external_knowledge": (
                    "Country code 'XX' represents Foobar in shops.country_code"
                ),
            }
        )
        evidence = ground_schema(task, idx, llm=mock_llm)
        # At least one note should encode the (Foobar, shops.country_code, XX) triple.
        assert any("value_mapping" in n for n in evidence.notes)
        assert any("XX" in n for n in evidence.notes)

    def test_no_value_mapping_when_evidence_lacks_quoted_literal(self):
        idx = _index()
        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "required_tables": ["orders"],
            "optional_tables": [],
            "required_columns": [],
            "value_mentions": [],
            "confidence": 0.9,
        }
        task = _task(
            meta={"external_knowledge": "Just a description without literals."}
        )
        evidence = ground_schema(task, idx, llm=mock_llm)
        assert evidence.notes == [] or all(
            "value_mapping" not in n for n in evidence.notes
        )
