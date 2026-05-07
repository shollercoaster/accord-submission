from __future__ import annotations

import re
from typing import List


_FORBIDDEN = {
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "replace",
    "truncate",
}


def lint_sql(sql: str, dialect: str) -> List[str]:
    issues: List[str] = []
    if not sql or not sql.strip():
        return ["empty sql"]
    lowered = sql.lower()
    for token in _FORBIDDEN:
        if re.search(rf"\b{token}\b", lowered):
            issues.append(f"forbidden statement: {token}")
    if not re.search(r"\bselect\b", lowered) and not re.search(r"\bwith\b", lowered):
        issues.append("query must be read-only select")
    return issues
