"""Tests for the deterministic accord-level inference helpers in
``nl2sql.agents.spec``: ``_infer_distinct`` and ``_infer_window_rank``.

All schemas here are synthetic (``events``, ``places``, ``players``,
``leaderboard``). They are intentionally unrelated to any benchmark.
"""

from __future__ import annotations

import pytest

from nl2sql.agents.spec import _infer_distinct, _infer_window_rank
from nl2sql.contracts import (
    Evidence,
    FilterSpec,
    JoinSpec,
    OrderSpec,
    SelectExpr,
    Spec,
)
from nl2sql.schema_types import parse_ddl


# ---------------------------------------------------------------------------
# Schema fixtures (synthetic — never BIRD/Spider)
# ---------------------------------------------------------------------------


@pytest.fixture
def event_place_schema():
    """events (many) → places (one)."""
    ddl = """
    CREATE TABLE places (
        id INTEGER PRIMARY KEY,
        lat REAL,
        lng REAL,
        city TEXT
    );

    CREATE TABLE events (
        event_id INTEGER PRIMARY KEY,
        name TEXT,
        dt TEXT,
        place_id INTEGER REFERENCES places(id)
    );
    """
    return parse_ddl(ddl)


@pytest.fixture
def player_schema():
    """A single ``players`` table — useful for single-table negative cases."""
    ddl = """
    CREATE TABLE players (
        id INTEGER PRIMARY KEY,
        name TEXT,
        score INTEGER
    );
    """
    return parse_ddl(ddl)


@pytest.fixture
def player_leaderboard_schema():
    """players (many) ← leaderboard (one row per (player, season))."""
    ddl = """
    CREATE TABLE players (
        id INTEGER PRIMARY KEY,
        name TEXT,
        score INTEGER
    );

    CREATE TABLE leaderboard (
        entry_id INTEGER PRIMARY KEY,
        player_id INTEGER REFERENCES players(id),
        season TEXT,
        points INTEGER
    );
    """
    return parse_ddl(ddl)


# ---------------------------------------------------------------------------
# DISTINCT inference
# ---------------------------------------------------------------------------


class TestInferDistinct:
    def test_fires_on_entity_attribute_join(self, event_place_schema):
        """SELECT a place's lat/lng joined through events should set DISTINCT.

        Question matches the entity-attribute pattern ("the lat and lng of
        the place where ..."), all SELECT columns belong to ``places``, and
        the join through ``events`` could yield duplicate rows when an event
        repeats at the same place.
        """
        spec = Spec(
            select=[
                SelectExpr(column="places.lat"),
                SelectExpr(column="places.lng"),
            ],
            from_tables=["events"],
            joins=[
                JoinSpec(
                    table="places",
                    join_type="INNER",
                    on_left="events.place_id",
                    on_right="places.id",
                )
            ],
            where=[FilterSpec(column="events.name", op="=", value="X")],
        )
        evidence = Evidence(
            tables=["events", "places"],
            columns=["places.lat", "places.lng"],
        )
        question = "What are the lat and lng of the place where event X happened?"

        assert _infer_distinct(spec, evidence, event_place_schema, question) is True

    def test_not_inferred_on_count_aggregate(self, event_place_schema):
        """COUNT/SUM/AVG queries already handle multiplicity — no DISTINCT."""
        spec = Spec(
            select=[SelectExpr(column="*", aggregation="COUNT", alias="n")],
            from_tables=["events"],
            joins=[
                JoinSpec(
                    table="places",
                    join_type="INNER",
                    on_left="events.place_id",
                    on_right="places.id",
                )
            ],
            where=[FilterSpec(column="places.city", op="=", value="Boston")],
        )
        evidence = Evidence(tables=["events", "places"])
        question = "How many events happened in Boston?"

        assert _infer_distinct(spec, evidence, event_place_schema, question) is False

    def test_not_inferred_on_sum_aggregate(self, player_leaderboard_schema):
        """SUM with a join — still no DISTINCT (aggregation handles it)."""
        spec = Spec(
            select=[SelectExpr(column="leaderboard.points", aggregation="SUM", alias="total")],
            from_tables=["players"],
            joins=[
                JoinSpec(
                    table="leaderboard",
                    join_type="INNER",
                    on_left="players.id",
                    on_right="leaderboard.player_id",
                )
            ],
            where=[FilterSpec(column="players.name", op="=", value="Alice")],
        )
        evidence = Evidence(tables=["players", "leaderboard"])
        question = "What is the total of leaderboard points for Alice?"

        assert _infer_distinct(spec, evidence, player_leaderboard_schema, question) is False

    def test_not_inferred_on_single_table(self, player_schema):
        """No JOIN → no possible duplicates from the join → no DISTINCT."""
        spec = Spec(
            select=[SelectExpr(column="players.score")],
            from_tables=["players"],
            where=[FilterSpec(column="players.name", op="=", value="Alice")],
        )
        evidence = Evidence(tables=["players"])
        question = "What is the score of player Alice?"

        assert _infer_distinct(spec, evidence, player_schema, question) is False

    def test_not_inferred_when_select_mixes_tables(self, event_place_schema):
        """SELECT spans both join sides → not a clean entity-attribute query."""
        spec = Spec(
            select=[
                SelectExpr(column="places.lat"),
                SelectExpr(column="events.dt"),
            ],
            from_tables=["events"],
            joins=[
                JoinSpec(
                    table="places",
                    join_type="INNER",
                    on_left="events.place_id",
                    on_right="places.id",
                )
            ],
            where=[FilterSpec(column="events.name", op="=", value="X")],
        )
        evidence = Evidence(tables=["events", "places"])
        question = "What are the lat and dt of event X?"

        assert _infer_distinct(spec, evidence, event_place_schema, question) is False

    def test_not_inferred_when_already_distinct(self, event_place_schema):
        """Idempotent: don't fire if DISTINCT is already set."""
        spec = Spec(
            select=[SelectExpr(column="places.lat"), SelectExpr(column="places.lng")],
            from_tables=["events"],
            joins=[
                JoinSpec(
                    table="places",
                    join_type="INNER",
                    on_left="events.place_id",
                    on_right="places.id",
                )
            ],
            where=[FilterSpec(column="events.name", op="=", value="X")],
            distinct=True,
        )
        evidence = Evidence(tables=["events", "places"])
        question = "What are the lat and lng of the place where event X happened?"

        assert _infer_distinct(spec, evidence, event_place_schema, question) is False

    def test_not_inferred_with_group_by(self, event_place_schema):
        """GROUP BY collapses duplicates already — don't add DISTINCT."""
        spec = Spec(
            select=[SelectExpr(column="places.city")],
            from_tables=["events"],
            joins=[
                JoinSpec(
                    table="places",
                    join_type="INNER",
                    on_left="events.place_id",
                    on_right="places.id",
                )
            ],
            group_by=["places.city"],
        )
        evidence = Evidence(tables=["events", "places"])
        question = "List the city of the place per event."

        assert _infer_distinct(spec, evidence, event_place_schema, question) is False


# ---------------------------------------------------------------------------
# RANK() / window-function inference
# ---------------------------------------------------------------------------


class TestInferWindowRank:
    def test_fires_on_rank_question(self):
        """\"rank the players by score\" should produce a RANK() column."""
        spec = Spec(
            select=[
                SelectExpr(column="players.name"),
                SelectExpr(column="players.score"),
            ],
            from_tables=["players"],
            order_by=[OrderSpec(column="players.score", direction="DESC")],
        )
        question = "Rank the players by score"

        rank_expr = _infer_window_rank(question, spec)

        assert rank_expr is not None
        assert "RANK() OVER" in rank_expr.column
        # Metric must come from existing SELECT/ORDER BY — not invented.
        assert "players.score" in rank_expr.column
        assert "DESC" in rank_expr.column.upper()
        # Alias must end with _rank.
        assert rank_expr.column.lower().rstrip().endswith("_rank")

    def test_fires_on_with_their_rank_phrase(self):
        spec = Spec(
            select=[
                SelectExpr(column="players.name"),
                SelectExpr(column="players.score"),
            ],
            from_tables=["players"],
            order_by=[OrderSpec(column="players.score", direction="DESC")],
        )
        question = "List players with their rank by score"

        rank_expr = _infer_window_rank(question, spec)
        assert rank_expr is not None
        assert "RANK() OVER" in rank_expr.column

    def test_not_inferred_on_top_n(self):
        """\"top 5 ... by score\" is LIMIT, not RANK."""
        spec = Spec(
            select=[
                SelectExpr(column="players.name"),
                SelectExpr(column="players.score"),
            ],
            from_tables=["players"],
            order_by=[OrderSpec(column="players.score", direction="DESC")],
            limit=5,
        )
        question = "Show the top 5 players by score"

        assert _infer_window_rank(question, spec) is None

    def test_not_inferred_on_first_n(self):
        spec = Spec(
            select=[
                SelectExpr(column="players.name"),
                SelectExpr(column="players.score"),
            ],
            from_tables=["players"],
            order_by=[OrderSpec(column="players.score", direction="DESC")],
            limit=3,
        )
        question = "Give me the first 3 players ranked by score"

        # "first 3" must veto, even though "ranked" appears.
        assert _infer_window_rank(question, spec) is None

    def test_not_inferred_on_aggregate_question(self):
        """Aggregate queries don't get a RANK() column added."""
        spec = Spec(
            select=[
                SelectExpr(column="players.name"),
                SelectExpr(column="players.score", aggregation="SUM", alias="total"),
            ],
            from_tables=["players"],
            group_by=["players.name"],
        )
        question = "Rank the players by their total score"

        assert _infer_window_rank(question, spec) is None

    def test_not_inferred_without_metric(self):
        """Without an ORDER BY or numeric metric in SELECT, we don't invent one."""
        spec = Spec(
            select=[SelectExpr(column="players.name")],
            from_tables=["players"],
        )
        question = "Rank the players"

        assert _infer_window_rank(question, spec) is None

    def test_not_inferred_when_already_has_window(self):
        """Don't double-add a window function."""
        spec = Spec(
            select=[
                SelectExpr(column="players.name"),
                SelectExpr(column="players.score"),
                SelectExpr(column="RANK() OVER (ORDER BY players.score DESC) AS player_rank"),
            ],
            from_tables=["players"],
            order_by=[OrderSpec(column="players.score", direction="DESC")],
        )
        question = "Rank the players by score"

        assert _infer_window_rank(question, spec) is None

    def test_not_inferred_without_trigger(self):
        """No rank/place phrasing → no RANK() column."""
        spec = Spec(
            select=[
                SelectExpr(column="players.name"),
                SelectExpr(column="players.score"),
            ],
            from_tables=["players"],
            order_by=[OrderSpec(column="players.score", direction="DESC")],
        )
        question = "Show the players sorted by score"

        assert _infer_window_rank(question, spec) is None
