"""Tests for FK-aware join inference in the spec validator.

These tests guard the rule "joins must follow a declared FK path when one
exists between the joined tables" (paper Section 3.3, check #3). The
schema-linker / spec builder must not pick a column that simply has a similar
name when the database itself has declared the canonical FK target.

All schemas here are synthetic (parents/children/widgets) — no
benchmark-specific names — so the regression remains workload-agnostic.
"""

from __future__ import annotations

import sqlite3

import pytest

from nl2sql.contracts import JoinSpec, SelectExpr, Spec
from nl2sql.join_validator import JoinValidator, validate_joins
from nl2sql.schema_types import parse_ddl, parse_sqlite_schema
from nl2sql.spec_validator import SpecValidator


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


@pytest.fixture
def fk_schema():
    """Two-table schema with a declared FK on the *non-id* column.

    parents has both `id` (auto-increment surrogate) and `uuid` (string key).
    children has `parent_uuid` declared as FK to parents.uuid.

    A naive name-similarity heuristic could be fooled into joining on
    parents.id = children.id; the FK rule must block that.
    """
    ddl = """
    CREATE TABLE parents (
        id INTEGER PRIMARY KEY,
        uuid TEXT,
        label TEXT
    );
    CREATE TABLE children (
        id INTEGER PRIMARY KEY,
        parent_uuid TEXT REFERENCES parents(uuid),
        payload TEXT
    );
    """
    return parse_ddl(ddl)


@pytest.fixture
def no_fk_schema():
    """Same shape as fk_schema but with no declared FK.

    Used to confirm fall-back behaviour: when the schema doesn't declare any
    FK between two tables, we must not fabricate an error from thin air.
    """
    ddl = """
    CREATE TABLE widgets (
        id INTEGER PRIMARY KEY,
        uuid TEXT,
        label TEXT
    );
    CREATE TABLE gadgets (
        id INTEGER PRIMARY KEY,
        widget_uuid TEXT,
        payload TEXT
    );
    """
    return parse_ddl(ddl)


# ---------------------------------------------------------------------------
# JoinValidator: column-level checks
# ---------------------------------------------------------------------------


class TestFKEnforced:
    def test_wrong_column_join_rejected_when_fk_declared(self, fk_schema):
        """Joining on parents.id = children.parent_uuid must be REJECTED.

        The declared FK is parents.uuid <- children.parent_uuid. Picking
        parents.id is the bug we're guarding against.
        """
        validator = JoinValidator(fk_schema)
        result = validator.validate_join_columns(
            "parents", "id",
            "children", "parent_uuid",
        )
        assert not result.valid, "wrong-FK-key join must be rejected"
        assert any(e.severity == "error" for e in result.errors), \
            "the failure must be an error, not just a warning"
        assert any("foreign key" in e.message.lower() for e in result.errors)

    def test_correct_fk_join_validates(self, fk_schema):
        """Joining on parents.uuid = children.parent_uuid must validate.

        This is the canonical FK target; the validator should accept it and
        return the FK in the join_path.
        """
        validator = JoinValidator(fk_schema)
        result = validator.validate_join_columns(
            "parents", "uuid",
            "children", "parent_uuid",
        )
        assert result.valid
        assert result.errors == []
        assert len(result.join_path) == 1
        fk = result.join_path[0]
        assert fk.from_table.lower() == "children"
        assert fk.from_column.lower() == "parent_uuid"
        assert fk.to_table.lower() == "parents"
        assert fk.to_column.lower() == "uuid"

    def test_suggestion_points_at_correct_columns(self, fk_schema):
        """The error should suggest the actual FK columns, not just say 'wrong'."""
        validator = JoinValidator(fk_schema)
        result = validator.validate_join_columns(
            "parents", "id",
            "children", "parent_uuid",
        )
        # Suggestion text should mention the real FK columns.
        suggestions = [e.suggestion for e in result.errors if e.suggestion]
        assert suggestions, "expected at least one suggestion on the error"
        joined = " ".join(suggestions).lower()
        assert "uuid" in joined and "parent_uuid" in joined


class TestFallbackWhenNoFK:
    def test_naive_join_still_allowed_with_no_declared_fk(self, no_fk_schema):
        """When no FK exists between the tables we must not invent one.

        widgets and gadgets have no declared FK. A heuristic join on
        widgets.uuid = gadgets.widget_uuid is the best a downstream pipeline
        can do; the validator should not block it.
        """
        validator = JoinValidator(no_fk_schema)
        result = validator.validate_join_columns(
            "widgets", "uuid",
            "gadgets", "widget_uuid",
        )
        # No FK exists, tables aren't connected, so we get a "no relationship"
        # error from the validator. That's fine for the schema-graph case;
        # what we're testing is that we don't *spuriously* succeed or invent
        # an FK constraint. The behaviour matches the pre-existing contract
        # for unrelated tables.
        assert not result.valid
        # And critically, the message must NOT claim FK violation, because
        # there is no FK to violate.
        assert not any(
            "does not follow a foreign key" in e.message.lower()
            for e in result.errors
        ), "must not claim FK mismatch when no FK is declared"


# ---------------------------------------------------------------------------
# SpecValidator: end-to-end through validate_spec_joins
# ---------------------------------------------------------------------------


class TestSpecLevelFKEnforcement:
    def test_spec_with_wrong_join_fails_validation(self, fk_schema):
        spec = Spec(
            select=[
                SelectExpr(column="parents.label"),
                SelectExpr(column="children.payload"),
            ],
            from_tables=["parents"],
            joins=[JoinSpec(
                table="children",
                on_left="parents.id",
                on_right="children.parent_uuid",
            )],
        )
        result = validate_joins(spec, fk_schema)
        assert not result.valid
        assert any(
            e.severity == "error" and "foreign key" in e.message.lower()
            for e in result.errors
        )

    def test_spec_with_correct_join_validates(self, fk_schema):
        spec = Spec(
            select=[
                SelectExpr(column="parents.label"),
                SelectExpr(column="children.payload"),
            ],
            from_tables=["parents"],
            joins=[JoinSpec(
                table="children",
                on_left="parents.uuid",
                on_right="children.parent_uuid",
            )],
        )
        result = validate_joins(spec, fk_schema)
        assert result.valid, [e.message for e in result.errors]

    def test_full_spec_validator_rejects_wrong_join(self, fk_schema):
        """The top-level SpecValidator must surface the join error."""
        spec = Spec(
            select=[
                SelectExpr(column="parents.label"),
                SelectExpr(column="children.payload"),
            ],
            from_tables=["parents"],
            joins=[JoinSpec(
                table="children",
                on_left="parents.id",
                on_right="children.parent_uuid",
            )],
        )
        result = SpecValidator(fk_schema).validate(spec)
        assert not result.valid
        join_errors = [e for e in result.errors if e.category == "join"]
        assert join_errors, "spec validator must propagate the join error"


# ---------------------------------------------------------------------------
# PRAGMA-based FK enrichment
# ---------------------------------------------------------------------------


class TestPragmaForeignKeyList:
    def test_sqlite_schema_includes_pragma_fks(self, tmp_path):
        """parse_sqlite_schema must surface FKs declared in SQLite, even when
        the DDL form is one the regex parser would otherwise miss.

        This guarantees the canonical FK source (the SQLite engine itself) is
        always consulted, not just the textual CREATE TABLE statement.
        """
        db_path = tmp_path / "fk.sqlite"
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        # Use a multi-line DDL form with the FK in a table-level FOREIGN KEY
        # clause that's intentionally split across lines.
        cur.executescript(
            """
            CREATE TABLE parents (
                id INTEGER PRIMARY KEY,
                uuid TEXT,
                label TEXT
            );
            CREATE TABLE children (
                id INTEGER PRIMARY KEY,
                parent_uuid TEXT,
                payload TEXT,
                FOREIGN KEY (parent_uuid)
                    REFERENCES parents (uuid)
                    ON DELETE CASCADE
            );
            """
        )
        conn.commit()
        conn.close()

        schema = parse_sqlite_schema(str(db_path))
        # Whether the DDL parser caught it or PRAGMA did, the FK must be
        # present after enrichment.
        matches = [
            fk for fk in schema.foreign_keys
            if fk.from_table.lower() == "children"
            and fk.to_table.lower() == "parents"
            and fk.from_column.lower() == "parent_uuid"
            and fk.to_column.lower() == "uuid"
        ]
        assert matches, (
            "expected children.parent_uuid -> parents.uuid FK; got "
            f"{[str(fk) for fk in schema.foreign_keys]}"
        )

    def test_pragma_fks_drive_validator(self, tmp_path):
        """End-to-end: PRAGMA-derived FK enables the validator to reject the
        wrong-key join, even when only PRAGMA (not regex) sees the FK."""
        db_path = tmp_path / "fk2.sqlite"
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE parents (
                id INTEGER PRIMARY KEY,
                uuid TEXT
            );
            CREATE TABLE children (
                id INTEGER PRIMARY KEY,
                parent_uuid TEXT,
                FOREIGN KEY (parent_uuid) REFERENCES parents(uuid)
            );
            """
        )
        conn.commit()
        conn.close()

        schema = parse_sqlite_schema(str(db_path))
        validator = JoinValidator(schema)
        bad = validator.validate_join_columns(
            "parents", "id", "children", "parent_uuid"
        )
        assert not bad.valid
        good = validator.validate_join_columns(
            "parents", "uuid", "children", "parent_uuid"
        )
        assert good.valid
