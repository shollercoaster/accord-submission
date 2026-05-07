from __future__ import annotations

import logging
import sqlite3
from typing import Dict, List

logger = logging.getLogger("nl2sql")


def _connect_sqlite(db_path: str) -> sqlite3.Connection:
    return sqlite3.connect(db_path)


def _quote_ident(name: str) -> str:
    escaped = name.replace('"', '""')
    return f"\"{escaped}\""


def sample_values(db_path: str, table: str, column: str, k: int = 20, dialect: str = "sqlite") -> List[str]:
    if dialect.lower() != "sqlite":
        raise RuntimeError(f"unsupported dialect for profiling: {dialect}")
    conn = _connect_sqlite(db_path)
    cur = conn.cursor()
    q_table = _quote_ident(table)
    q_col = _quote_ident(column)
    sql = f"SELECT DISTINCT {q_col} FROM {q_table} WHERE {q_col} IS NOT NULL LIMIT {k}"
    try:
        cur.execute(sql)
        rows = cur.fetchall()
        values = [str(row[0]) for row in rows]
    finally:
        conn.close()
    return values


def sample_text_columns(
    db_path: str,
    table: str,
    columns: List[str],
    k: int = 5,
    dialect: str = "sqlite",
) -> Dict[str, List[str]]:
    """Sample distinct values from multiple columns in a table.

    Returns a dict mapping column name to sampled values.
    Only works for SQLite.
    """
    if dialect.lower() != "sqlite":
        logger.warning(
            "sample_text_columns: unsupported dialect %r for table %r; skipping",
            dialect,
            table,
        )
        return {col: [] for col in columns}
    result: Dict[str, List[str]] = {col: [] for col in columns}
    try:
        conn = _connect_sqlite(db_path)
    except Exception as exc:
        logger.warning(
            "sample_text_columns: failed to open db for table=%r: %s: %s",
            table,
            type(exc).__name__,
            exc,
        )
        return result
    try:
        q_table = _quote_ident(table)
        for col in columns:
            q_col = _quote_ident(col)
            sql = (
                f"SELECT DISTINCT {q_col} FROM {q_table} "
                f"WHERE {q_col} IS NOT NULL LIMIT {k}"
            )
            cur = conn.cursor()
            try:
                cur.execute(sql)
                rows = cur.fetchall()
                result[col] = [str(row[0]) for row in rows]
            except Exception as exc:
                logger.warning(
                    "sample_text_columns: sampling failed for %s.%s: %s: %s",
                    table,
                    col,
                    type(exc).__name__,
                    exc,
                )
                result[col] = []
            finally:
                cur.close()
    finally:
        conn.close()
    return result


def profile_column(db_path: str, table: str, column: str, dialect: str = "sqlite") -> Dict[str, str]:
    if dialect.lower() != "sqlite":
        raise RuntimeError(f"unsupported dialect for profiling: {dialect}")
    conn = _connect_sqlite(db_path)
    cur = conn.cursor()
    q_table = _quote_ident(table)
    q_col = _quote_ident(column)
    stats: Dict[str, str] = {}
    try:
        cur.execute(f"SELECT COUNT(*) FROM {q_table}")
        stats["row_count"] = str(cur.fetchone()[0])
        cur.execute(f"SELECT COUNT({q_col}) FROM {q_table}")
        stats["non_null_count"] = str(cur.fetchone()[0])
        cur.execute(f"SELECT MIN({q_col}), MAX({q_col}) FROM {q_table}")
        row = cur.fetchone()
        if row:
            stats["min"] = str(row[0])
            stats["max"] = str(row[1])
    finally:
        conn.close()
    return stats
