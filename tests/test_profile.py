"""Tests for value-sampling helpers in ``nl2sql.tools.profile``.

These tests use synthetic schemas (``widgets``, ``samples``) and verify
that sampling failures on one column do not poison sibling columns'
results. A regression of this guarantee silently strips per-column
sample annotations from the grounded prompt and causes the LLM to
hallucinate literal values (e.g. emitting ``'oxygen'`` when the column
actually stores ``'o'``).
"""
from __future__ import annotations

import logging
import os
import sqlite3
import tempfile
from typing import Iterator

import pytest

from nl2sql.tools.profile import sample_text_columns


@pytest.fixture()
def synthetic_db() -> Iterator[str]:
    """Create a small SQLite DB with two text columns, then tear it down."""
    fd, path = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE widgets (
                code TEXT,
                shape TEXT
            );
            INSERT INTO widgets VALUES ('a', 'square');
            INSERT INTO widgets VALUES ('b', 'circle');
            INSERT INTO widgets VALUES ('c', 'square');
            """
        )
        conn.commit()
    finally:
        conn.close()
    try:
        yield path
    finally:
        os.unlink(path)


class TestSampleTextColumnsPerColumnIndependence:
    # Use a malformed identifier (containing a quote that escapes the
    # quoted-ident wrapper) so that one column's query genuinely raises a
    # SQLite parse error while siblings remain valid. The behaviour we
    # care about is: one broken column must not poison the others.
    BAD_COL = 'broken"col'

    def test_one_bad_column_does_not_poison_siblings(
        self, synthetic_db: str, caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Force a per-column failure by monkey-patching the identifier
        # quoter to emit an unbalanced quote for the bad column. This
        # makes SQLite raise OperationalError on that column's query
        # while the sibling column query still works.
        from nl2sql.tools import profile as profile_mod

        original = profile_mod._quote_ident

        def broken_quote(name: str) -> str:
            if name == self.BAD_COL:
                return '"unclosed'  # malformed -> SQLite syntax error
            return original(name)

        monkeypatch.setattr(profile_mod, "_quote_ident", broken_quote)

        with caplog.at_level(logging.WARNING, logger="nl2sql"):
            result = sample_text_columns(
                synthetic_db,
                "widgets",
                [self.BAD_COL, "shape"],
                k=5,
                dialect="sqlite",
            )

        assert "shape" in result
        assert sorted(result["shape"]) == ["circle", "square"]
        assert result[self.BAD_COL] == []

    def test_warning_logged_on_failed_column(
        self, synthetic_db: str, caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from nl2sql.tools import profile as profile_mod

        original = profile_mod._quote_ident

        def broken_quote(name: str) -> str:
            if name == self.BAD_COL:
                return '"unclosed'
            return original(name)

        monkeypatch.setattr(profile_mod, "_quote_ident", broken_quote)

        with caplog.at_level(logging.WARNING, logger="nl2sql"):
            sample_text_columns(
                synthetic_db,
                "widgets",
                [self.BAD_COL, "shape"],
                k=5,
                dialect="sqlite",
            )

        warnings = [
            r for r in caplog.records
            if r.levelno == logging.WARNING and r.name == "nl2sql"
        ]
        assert any(
            self.BAD_COL in r.getMessage() and "widgets" in r.getMessage()
            for r in warnings
        ), f"expected per-column WARNING for widgets.{self.BAD_COL}, got: {[r.getMessage() for r in warnings]}"

    def test_all_good_columns_returned(self, synthetic_db: str) -> None:
        result = sample_text_columns(
            synthetic_db, "widgets", ["code", "shape"], k=5, dialect="sqlite",
        )
        assert sorted(result["code"]) == ["a", "b", "c"]
        assert sorted(result["shape"]) == ["circle", "square"]

    def test_unsupported_dialect_returns_empty_per_column(
        self, synthetic_db: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="nl2sql"):
            result = sample_text_columns(
                synthetic_db,
                "widgets",
                ["code", "shape"],
                k=5,
                dialect="postgres",
            )
        assert result == {"code": [], "shape": []}
        assert any(
            "unsupported dialect" in r.getMessage()
            for r in caplog.records
            if r.levelno == logging.WARNING
        )

    def test_bad_db_path_returns_empty_per_column(
        self, caplog: pytest.LogCaptureFixture, tmp_path
    ) -> None:
        # Use an unreachable directory so sqlite3.connect raises.
        bogus = str(tmp_path / "missing_dir" / "no_such_db.sqlite")
        with caplog.at_level(logging.WARNING, logger="nl2sql"):
            result = sample_text_columns(
                bogus, "widgets", ["code", "shape"], k=5, dialect="sqlite",
            )
        assert result == {"code": [], "shape": []}


class TestGroundingFallbackPerColumn:
    """Verify the grounding-layer fallback iterates per-column.

    Synthesizes a Task that points at a real DB and a SchemaIndex that
    advertises a non-existent column alongside a real one. The grounding
    code path must still produce ``column_samples`` for the real column.
    """

    def test_grounding_keeps_good_column_when_other_is_broken(
        self, synthetic_db: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import MagicMock

        from nl2sql.agents.grounding import ground_schema
        from nl2sql.contracts import Task
        from nl2sql.tools.schema import build_schema_index

        # Linker insists the table has both ``ghost`` and ``shape``; only
        # ``shape`` actually exists. The fallback should still capture
        # ``shape`` samples.
        idx = build_schema_index("widgets:\n  Columns: ghost, shape\n")

        mock_llm = MagicMock()
        mock_llm.complete_json.return_value = {
            "required_tables": ["widgets"],
            "optional_tables": [],
            "required_columns": ["widgets.shape"],
            "value_mentions": [],
            "confidence": 0.9,
        }
        task = Task(
            task_id="t-prof",
            question="how many shapes?",
            db_id="synthetic",
            dialect="sqlite",
            db_path=synthetic_db,
            meta={},
        )

        evidence = ground_schema(task, idx, llm=mock_llm)

        # The good column survives despite the ghost column raising.
        assert "widgets.shape" in evidence.column_samples
        assert sorted(evidence.column_samples["widgets.shape"]) == [
            "circle",
            "square",
        ]
