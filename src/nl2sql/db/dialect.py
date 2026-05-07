from __future__ import annotations

from enum import Enum


class Dialect(str, Enum):
    SQLITE = "sqlite"
    DUCKDB = "duckdb"
    BIGQUERY = "bigquery"
    SNOWFLAKE = "snowflake"


def normalize_dialect(value: str) -> str:
    return value.strip().lower()
