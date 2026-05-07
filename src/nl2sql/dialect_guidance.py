"""Shared dialect guidance for all SQL-generating agents.

Extracted from cte_planner._dialect_cte_guidance() so every agent
(generator, repair, verifier, spec, cte_planner) uses the same hints.
"""
from __future__ import annotations


def get_dialect_guidance(dialect: str) -> str:
    """Return dialect-specific SQL guidance text.

    This is the single source of truth for dialect hints across all agents.
    """
    normalized = (dialect or "").lower()
    if normalized == "sqlite":
        return (
            "Dialect: SQLite\n"
            "- Use julianday/strftime for date math.\n"
            "- Use COUNT(DISTINCT col) for uniqueness.\n"
            "- No FULL OUTER JOIN — use UNION of LEFT JOINs if needed.\n"
            "- LIMIT/OFFSET supported; no FETCH FIRST.\n"
            "- String concat via || operator.\n"
            "- Keep ORDER BY/LIMIT in the final SELECT unless a CTE explicitly requires it."
        )
    if normalized == "duckdb":
        return (
            "Dialect: DuckDB\n"
            "- Use standard SQL functions supported by DuckDB.\n"
            "- Prefer explicit casts when comparing mixed types.\n"
            "- Supports window functions, CTEs, QUALIFY clause.\n"
            "- Keep ORDER BY/LIMIT in the final SELECT unless a CTE explicitly requires it."
        )
    if normalized == "postgres":
        return (
            "Dialect: PostgreSQL\n"
            "- Use standard SQL date/string functions.\n"
            "- Supports window functions, CTEs (MATERIALIZED/NOT MATERIALIZED).\n"
            "- Use ILIKE for case-insensitive matching.\n"
            "- Keep ORDER BY/LIMIT in the final SELECT unless a CTE explicitly requires it."
        )
    if normalized == "mysql":
        return (
            "Dialect: MySQL\n"
            "- Use MySQL-specific date functions (DATE_FORMAT, DATEDIFF).\n"
            "- Use LIMIT for row limiting (no FETCH FIRST).\n"
            "- String concat via CONCAT() function.\n"
            "- Keep ORDER BY/LIMIT in the final SELECT unless a CTE explicitly requires it."
        )
    if normalized in {"snowflake", "bigquery"}:
        return (
            f"Dialect: {dialect}\n"
            "- Use syntax and functions native to this dialect.\n"
            "- Avoid relying on SQLite-specific date or string functions.\n"
            "- Keep ORDER BY/LIMIT in the final SELECT unless a CTE explicitly requires it."
        )
    return (
        "Dialect: unknown\n"
        "- Use portable SQL and avoid dialect-specific assumptions.\n"
        "- Keep ORDER BY/LIMIT in the final SELECT unless a CTE explicitly requires it."
    )
