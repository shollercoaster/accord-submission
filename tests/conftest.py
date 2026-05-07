import sqlite3

import pytest


@pytest.fixture()
def sample_db(tmp_path):
    path = tmp_path / "sample.sqlite"
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, value INTEGER)")
    cur.execute("INSERT INTO items (name, value) VALUES ('alpha', 10)")
    cur.execute("INSERT INTO items (name, value) VALUES ('beta', 20)")
    cur.execute("INSERT INTO items (name, value) VALUES ('gamma', 30)")
    conn.commit()
    conn.close()
    return str(path)
