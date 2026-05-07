from __future__ import annotations

import sqlite3


def connect_sqlite(db_path: str) -> sqlite3.Connection:
    return sqlite3.connect(db_path)
