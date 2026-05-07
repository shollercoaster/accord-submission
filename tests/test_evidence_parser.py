"""Tests for the generic evidence parser.

Uses synthetic table/column names that have no relationship to any benchmark
(BIRD, Spider, etc.). The parser must operate purely on the supplied schema
and evidence text without dataset-specific hardcoding.
"""
from __future__ import annotations

from nl2sql.agents.evidence_parser import (
    extract_referenced_columns,
    extract_referenced_tables,
    extract_value_mappings,
    parse_value_mapping_notes,
)


# ---------------------------------------------------------------------------
# extract_referenced_tables
# ---------------------------------------------------------------------------


class TestExtractReferencedTables:
    def test_finds_table_named_in_evidence(self):
        schema = ["orders", "events", "monthly_stats"]
        evidence = "Use the events table to compute the monthly aggregate."
        assert extract_referenced_tables(evidence, schema) == ["events"]

    def test_case_insensitive(self):
        schema = ["Orders", "Events"]
        evidence = "the EVENTS table"
        assert extract_referenced_tables(evidence, schema) == ["Events"]

    def test_word_boundary_no_substring_false_positive(self):
        # ``events_log`` should NOT match against the bare token ``events``.
        schema = ["events_log"]
        evidence = "use the events table"
        assert extract_referenced_tables(evidence, schema) == []

    def test_underscore_table_match(self):
        schema = ["monthly_stats", "orders"]
        evidence = "Look at monthly_stats for trends."
        assert extract_referenced_tables(evidence, schema) == ["monthly_stats"]

    def test_multiple_tables(self):
        schema = ["orders", "events", "monthly_stats", "users"]
        evidence = "Join events with monthly_stats; ignore users."
        result = extract_referenced_tables(evidence, schema)
        assert "events" in result
        assert "monthly_stats" in result
        assert "users" in result
        assert "orders" not in result

    def test_empty_inputs(self):
        assert extract_referenced_tables("", ["orders"]) == []
        assert extract_referenced_tables("text", []) == []

    def test_deterministic_order_follows_schema(self):
        schema = ["zeta", "alpha", "mu"]
        evidence = "use mu and alpha and zeta"
        # Output order should match schema order, not evidence order.
        assert extract_referenced_tables(evidence, schema) == ["zeta", "alpha", "mu"]


# ---------------------------------------------------------------------------
# extract_referenced_columns
# ---------------------------------------------------------------------------


class TestExtractReferencedColumns:
    def test_finds_long_column_unqualified(self):
        schema = {"orders": ["customer_email", "amount", "id"]}
        evidence = "Filter on customer_email when present."
        result = extract_referenced_columns(evidence, schema)
        assert result == {"orders": ["customer_email"]}

    def test_short_column_requires_qualification(self):
        # ``id`` is too short to match unqualified.
        schema = {"orders": ["id", "amount"]}
        assert extract_referenced_columns("the id is unique", schema) == {}
        # But qualified mention is accepted.
        assert extract_referenced_columns("orders.id is unique", schema) == {
            "orders": ["id"]
        }

    def test_multi_table_columns(self):
        schema = {
            "orders": ["customer_email", "total_price"],
            "events": ["event_type", "occurred_at"],
        }
        evidence = "Group by event_type; sum total_price."
        result = extract_referenced_columns(evidence, schema)
        assert result["orders"] == ["total_price"]
        assert result["events"] == ["event_type"]

    def test_empty_inputs(self):
        assert extract_referenced_columns("", {"orders": ["x"]}) == {}
        assert extract_referenced_columns("text", {}) == {}


# ---------------------------------------------------------------------------
# extract_value_mappings
# ---------------------------------------------------------------------------


class TestExtractValueMappings:
    def test_country_code_pattern(self):
        # Synthetic, non-BIRD example: a fake country code 'XX' for "Foobar".
        evidence = "The country code 'XX' represents Foobar in country_code"
        result = extract_value_mappings(evidence)
        assert any(value == "XX" for _, _, value in result)
        # The phrase should mention Foobar somewhere.
        joined = " | ".join(p for p, _, _ in result)
        assert "Foobar" in joined or any("Foobar" in p for p, _, _ in result)

    def test_refers_to_pattern(self):
        evidence = "Active status refers to 'A' in users.status"
        result = extract_value_mappings(evidence)
        triple = next((t for t in result if t[2] == "A"), None)
        assert triple is not None
        phrase, hint, value = triple
        assert "active" in phrase.lower()
        assert hint == "users.status"
        assert value == "A"

    def test_can_be_represented_as(self):
        evidence = "Premium tier can be represented as 'P' in subscriptions.tier"
        result = extract_value_mappings(evidence)
        assert any(
            "premium" in p.lower() and v == "P" and h == "subscriptions.tier"
            for p, h, v in result
        )

    def test_value_in_table_pattern(self):
        evidence = "value 'CLOSED' in orders.status means Finished"
        result = extract_value_mappings(evidence)
        assert any(
            v == "CLOSED" and "finished" in p.lower()
            for p, _, v in result
        )

    def test_no_mapping_for_plain_text(self):
        evidence = "There are several tables in this database."
        # No quoted literal -> no mappings.
        assert extract_value_mappings(evidence) == []

    def test_empty_input(self):
        assert extract_value_mappings("") == []


# ---------------------------------------------------------------------------
# parse_value_mapping_notes (round-trip helper)
# ---------------------------------------------------------------------------


class TestParseValueMappingNotes:
    def test_round_trip(self):
        notes = [
            "value_mapping: phrase='Foobar' hint='gas.Country' value='XX'",
            "unrelated note",
        ]
        out = parse_value_mapping_notes(notes)
        assert out == [("Foobar", "gas.Country", "XX")]

    def test_handles_empty_hint(self):
        notes = ["value_mapping: phrase='active' hint='' value='A'"]
        assert parse_value_mapping_notes(notes) == [("active", "", "A")]

    def test_ignores_non_matching(self):
        assert parse_value_mapping_notes(["random text"]) == []
        assert parse_value_mapping_notes([]) == []
