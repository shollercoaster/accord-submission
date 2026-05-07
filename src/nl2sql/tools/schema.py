from __future__ import annotations

import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List



@dataclass(frozen=True)
class SchemaIndex:
    tables: Dict[str, List[str]]
    tokens: Dict[str, Counter]


_STOP_WORDS = frozenset([
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
    'may', 'might', 'must', 'shall', 'can', 'need', 'dare', 'ought', 'used',
    'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into',
    'through', 'during', 'before', 'after', 'above', 'below', 'between',
    'and', 'but', 'or', 'nor', 'so', 'yet', 'both', 'either', 'neither',
    'not', 'only', 'own', 'same', 'than', 'too', 'very', 'just',
    'that', 'this', 'these', 'those', 'what', 'which', 'who', 'whom',
    'how', 'when', 'where', 'why', 'all', 'each', 'every', 'any', 'some',
])

def _tokenize(text: str) -> List[str]:
    # Split on non-alphanumeric (including underscores) to get individual words
    # e.g., "car_names" -> ["car", "names"], "model_list" -> ["model", "list"]
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    # Filter out stop words and very short tokens
    return [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]


def _quote_ident(name: str) -> str:
    escaped = name.replace('"', '""')
    return f"\"{escaped}\""


def _parse_schema_lines(schema_text: str) -> Dict[str, List[str]]:
    tables: Dict[str, List[str]] = {}
    current_table = ""
    for raw in schema_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = re.match(r"^([A-Za-z0-9_]+)\s*:\s*$", line)
        if match:
            current_table = match.group(1)
            tables.setdefault(current_table, [])
            continue
        if current_table:
            if line.lower().startswith("columns:"):
                cols = line.split(":", 1)[1]
                for col in cols.split(","):
                    col = col.strip().strip("`\"[]")
                    if col:
                        tables[current_table].append(col)
                continue
            if line.startswith("-"):
                continue
            col = line.split()[0].strip("`\"[]").rstrip(",")
            if col and col.lower() not in {"primary", "foreign", "constraint", "unique", "key"}:
                tables[current_table].append(col)
    return tables


def _parse_schema_ddl(schema_text: str) -> Dict[str, List[str]]:
    tables: Dict[str, List[str]] = {}
    current_table = ""
    for raw in schema_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = re.match(
            r"^create\s+table\s+(?:if\s+not\s+exists\s+)?([A-Za-z0-9_\"\`\[\]]+)",
            line,
            re.IGNORECASE,
        )
        if match:
            table = match.group(1).strip("`\"[]")
            current_table = table
            tables.setdefault(table, [])
            continue
        if current_table:
            if line.startswith(")"):
                current_table = ""
                continue
            if re.match(r"^(primary|foreign|constraint|unique|key)\b", line, re.IGNORECASE):
                continue
            col = line.split()[0].strip("`\"[]").rstrip(",")
            if col:
                tables[current_table].append(col)
    return tables


def load_schema_sqlite(db_path: str) -> str:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
    )
    tables = [row[0] for row in cur.fetchall()]
    lines: List[str] = []
    for table in tables:
        lines.append(f"{table}:")
        cur.execute(f"PRAGMA table_info({_quote_ident(table)});")
        cols = [row[1] for row in cur.fetchall()]
        if cols:
            lines.append("  Columns: " + ", ".join(cols))
    conn.close()
    return "\n".join(lines)


def build_schema_index(schema_text: str) -> SchemaIndex:
    if "create table" in schema_text.lower():
        tables = _parse_schema_ddl(schema_text)
    else:
        tables = _parse_schema_lines(schema_text)
    tokens: Dict[str, Counter] = {}
    for table, cols in tables.items():
        # Weight column tokens higher than table name tokens
        # Column match = 2 points, table name match = 1 point
        # Don't double-count: if token in both, only use column weight
        table_tokens = set(_tokenize(table))
        col_tokens = set()
        for col in cols:
            col_tokens.update(_tokenize(col))
        
        counter: Counter = Counter()
        # Column-only tokens get 2 points
        for t in col_tokens:
            counter[t] = 2
        # Table-only tokens (not in columns) get 1 point
        for t in table_tokens:
            if t not in col_tokens:
                counter[t] = 1
        tokens[table] = counter
    return SchemaIndex(tables=tables, tokens=tokens)


def _stem_token(token: str) -> str:
    """Simple stemming: remove common suffixes."""
    if token.endswith('ies'):
        return token[:-3] + 'y'
    if token.endswith('es'):
        return token[:-2]
    if token.endswith('s') and len(token) > 3:
        return token[:-1]
    if token.endswith('ing') and len(token) > 5:
        return token[:-3]
    if token.endswith('ed') and len(token) > 4:
        return token[:-2]
    return token


def search_schema(index: SchemaIndex, query: str, k: int = 8) -> List[str]:
    q_tokens = _tokenize(query)
    # Expand query tokens with stems
    q_expanded = set(q_tokens)
    for t in q_tokens:
        q_expanded.add(_stem_token(t))
    
    scores = []
    for table, token_counts in index.tokens.items():
        score = 0
        # Also expand table tokens for matching
        table_expanded = {}
        for t, c in token_counts.items():
            table_expanded[t] = c
            table_expanded[_stem_token(t)] = c
        
        for token in q_expanded:
            score += table_expanded.get(token, 0)
        scores.append((score, table))
    scores.sort(reverse=True)
    
    # Filter: only keep tables with score > 50% of top score (if top score >= 4)
    # This avoids including weakly-matching tables
    if scores and scores[0][0] >= 4:
        min_score = (scores[0][0] + 1) // 2 + 1  # Stricter: > 50%
        return [table for score, table in scores if score >= min_score][:k]
    
    return [table for score, table in scores if score > 0][:k]
