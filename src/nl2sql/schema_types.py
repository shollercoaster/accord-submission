"""Schema type system derived from DDL.

This module parses CREATE TABLE statements to extract:
- Column names and types
- Primary keys (identity columns)
- Foreign keys (relationships between tables)
- NOT NULL constraints

This replaces the heuristic-based grain system with actual schema-derived types.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger("nl2sql")


class SQLType(Enum):
    """SQL column types (simplified categories)."""
    INTEGER = auto()
    FLOAT = auto()
    STRING = auto()
    BOOLEAN = auto()
    DATE = auto()
    TIME = auto()
    DATETIME = auto()
    BLOB = auto()
    JSON = auto()
    UNKNOWN = auto()


# Map SQL type names to SQLType enum
_TYPE_MAP: Dict[str, SQLType] = {
    # Integer types
    "int": SQLType.INTEGER,
    "integer": SQLType.INTEGER,
    "smallint": SQLType.INTEGER,
    "bigint": SQLType.INTEGER,
    "tinyint": SQLType.INTEGER,
    "mediumint": SQLType.INTEGER,
    "serial": SQLType.INTEGER,
    "bigserial": SQLType.INTEGER,
    # Float types
    "float": SQLType.FLOAT,
    "double": SQLType.FLOAT,
    "real": SQLType.FLOAT,
    "decimal": SQLType.FLOAT,
    "numeric": SQLType.FLOAT,
    "number": SQLType.FLOAT,
    # String types
    "char": SQLType.STRING,
    "varchar": SQLType.STRING,
    "text": SQLType.STRING,
    "nchar": SQLType.STRING,
    "nvarchar": SQLType.STRING,
    "string": SQLType.STRING,
    "clob": SQLType.STRING,
    # Boolean
    "bool": SQLType.BOOLEAN,
    "boolean": SQLType.BOOLEAN,
    # Date/time types
    "date": SQLType.DATE,
    "time": SQLType.TIME,
    "datetime": SQLType.DATETIME,
    "timestamp": SQLType.DATETIME,
    "timestamptz": SQLType.DATETIME,
    # Binary
    "blob": SQLType.BLOB,
    "binary": SQLType.BLOB,
    "varbinary": SQLType.BLOB,
    "bytea": SQLType.BLOB,
    # JSON
    "json": SQLType.JSON,
    "jsonb": SQLType.JSON,
}


def parse_sql_type(type_str: str) -> SQLType:
    """Parse a SQL type string into SQLType enum."""
    # Normalize: lowercase, strip whitespace, remove size specs
    normalized = type_str.lower().strip()
    # Remove size/precision: VARCHAR(100) -> varchar
    normalized = re.sub(r"\s*\([^)]*\)", "", normalized)
    # Remove unsigned, etc.
    normalized = normalized.split()[0] if normalized else ""
    
    return _TYPE_MAP.get(normalized, SQLType.UNKNOWN)


@dataclass(frozen=True)
class Column:
    """A column in a table with its type and constraints."""
    name: str
    sql_type: SQLType
    type_raw: str           # Original type string from DDL
    nullable: bool = True
    is_primary_key: bool = False
    default: Optional[str] = None


@dataclass(frozen=True)
class ForeignKey:
    """A foreign key relationship.
    
    Supports both single-column and composite foreign keys.
    For composite keys, from_columns and to_columns are tuples.
    """
    from_table: str
    from_columns: Tuple[str, ...]  # Tuple for composite FK support
    to_table: str
    to_columns: Tuple[str, ...]    # Tuple for composite FK support
    
    # Convenience properties for single-column FKs (common case)
    @property
    def from_column(self) -> str:
        return self.from_columns[0] if self.from_columns else ""
    
    @property
    def to_column(self) -> str:
        return self.to_columns[0] if self.to_columns else ""
    
    @property
    def is_composite(self) -> bool:
        return len(self.from_columns) > 1
    
    def __str__(self) -> str:
        if self.is_composite:
            from_cols = ", ".join(self.from_columns)
            to_cols = ", ".join(self.to_columns)
            return f"{self.from_table}({from_cols}) -> {self.to_table}({to_cols})"
        return f"{self.from_table}.{self.from_column} -> {self.to_table}.{self.to_column}"


@dataclass
class Table:
    """A table with its columns and constraints."""
    name: str
    columns: Dict[str, Column] = field(default_factory=dict)
    primary_key: List[str] = field(default_factory=list)
    
    def get_column(self, name: str) -> Optional[Column]:
        """Get column by name (case-insensitive)."""
        name_lower = name.lower()
        for col_name, col in self.columns.items():
            if col_name.lower() == name_lower:
                return col
        return None
    
    def column_names(self) -> List[str]:
        return list(self.columns.keys())


@dataclass
class SchemaGraph:
    """Complete schema with tables, columns, and foreign key relationships."""
    tables: Dict[str, Table] = field(default_factory=dict)
    foreign_keys: List[ForeignKey] = field(default_factory=list)
    
    # Indexes for fast lookup
    _fk_from_index: Dict[Tuple[str, str], List[ForeignKey]] = field(default_factory=dict)
    _fk_to_index: Dict[Tuple[str, str], List[ForeignKey]] = field(default_factory=dict)
    _table_edges: Dict[str, Set[str]] = field(default_factory=dict)
    
    def add_table(self, table: Table) -> None:
        self.tables[table.name.lower()] = table
    
    def add_foreign_key(self, fk: ForeignKey) -> None:
        self.foreign_keys.append(fk)
        
        # Update indexes for each column in the FK (supports composite keys)
        for from_col in fk.from_columns:
            from_key = (fk.from_table.lower(), from_col.lower())
            if from_key not in self._fk_from_index:
                self._fk_from_index[from_key] = []
            self._fk_from_index[from_key].append(fk)
        
        for to_col in fk.to_columns:
            to_key = (fk.to_table.lower(), to_col.lower())
            if to_key not in self._fk_to_index:
                self._fk_to_index[to_key] = []
            self._fk_to_index[to_key].append(fk)
        
        # Update edge index (bidirectional)
        from_table = fk.from_table.lower()
        to_table = fk.to_table.lower()
        if from_table not in self._table_edges:
            self._table_edges[from_table] = set()
        if to_table not in self._table_edges:
            self._table_edges[to_table] = set()
        self._table_edges[from_table].add(to_table)
        self._table_edges[to_table].add(from_table)
    
    def get_table(self, name: str) -> Optional[Table]:
        return self.tables.get(name.lower())
    
    def get_column(self, table: str, column: str) -> Optional[Column]:
        tbl = self.get_table(table)
        if tbl:
            return tbl.get_column(column)
        return None
    
    def get_fks_from(self, table: str, column: str) -> List[ForeignKey]:
        """Get foreign keys originating from this column."""
        return self._fk_from_index.get((table.lower(), column.lower()), [])
    
    def get_fks_to(self, table: str, column: str) -> List[ForeignKey]:
        """Get foreign keys pointing to this column."""
        return self._fk_to_index.get((table.lower(), column.lower()), [])
    
    def tables_connected(self, table1: str, table2: str) -> bool:
        """Check if two tables are directly connected via FK."""
        edges = self._table_edges.get(table1.lower(), set())
        return table2.lower() in edges
    
    def find_join_path(self, from_table: str, to_table: str, max_hops: int = 3) -> Optional[List[ForeignKey]]:
        """Find a path of FKs between two tables (BFS)."""
        from_lower = from_table.lower()
        to_lower = to_table.lower()
        
        if from_lower == to_lower:
            return []
        
        if from_lower not in self.tables or to_lower not in self.tables:
            return None
        
        # BFS
        from collections import deque
        queue: deque[tuple[str, List[ForeignKey]]] = deque([(from_lower, [])])
        visited = {from_lower}
        
        while queue:
            current, path = queue.popleft()
            
            if len(path) >= max_hops:
                continue
            
            # Check all FKs from current table
            for fk in self.foreign_keys:
                next_table = None
                if fk.from_table.lower() == current:
                    next_table = fk.to_table.lower()
                elif fk.to_table.lower() == current:
                    next_table = fk.from_table.lower()
                
                if next_table and next_table not in visited:
                    new_path = path + [fk]
                    if next_table == to_lower:
                        return new_path
                    visited.add(next_table)
                    queue.append((next_table, new_path))
        
        return None
    
    def is_primary_key(self, table: str, column: str) -> bool:
        """Check if column is part of primary key."""
        tbl = self.get_table(table)
        if tbl:
            return column.lower() in [pk.lower() for pk in tbl.primary_key]
        return False
    
    def get_column_type(self, table: str, column: str) -> Optional[SQLType]:
        """Get the type of a column."""
        col = self.get_column(table, column)
        return col.sql_type if col else None
    
    def summary(self) -> str:
        """Return a summary of the schema."""
        lines = [f"Schema: {len(self.tables)} tables, {len(self.foreign_keys)} foreign keys"]
        for table in self.tables.values():
            pk_str = f" (PK: {', '.join(table.primary_key)})" if table.primary_key else ""
            lines.append(f"  {table.name}{pk_str}: {len(table.columns)} columns")
        return "\n".join(lines)


# --- DDL Parsing ---

def _strip_quotes(s: str) -> str:
    """Remove surrounding quotes/brackets from identifier."""
    s = s.strip()
    if (s.startswith('"') and s.endswith('"')) or \
       (s.startswith("'") and s.endswith("'")) or \
       (s.startswith('[') and s.endswith(']')) or \
       (s.startswith('`') and s.endswith('`')):
        return s[1:-1]
    return s


# Regex pattern for identifiers (supports quoted identifiers with spaces)
# Matches: word, "quoted identifier", [bracketed identifier], `backtick identifier`
_IDENT_PATTERN = r'(?:"[^"]+"|\'[^\']+\'|\[[^\]]+\]|`[^`]+`|\w+)'


def _parse_column_def(col_def: str, table_name: str) -> Tuple[Optional[Column], Optional[ForeignKey]]:
    """Parse a single column definition.
    
    Returns (Column, optional ForeignKey if inline REFERENCES found)
    """
    col_def = col_def.strip()
    if not col_def:
        return None, None
    
    # Skip constraints that aren't column definitions
    col_def_upper = col_def.upper()
    if col_def_upper.startswith(("PRIMARY KEY", "FOREIGN KEY", "UNIQUE", "CHECK", "CONSTRAINT")):
        return None, None
    
    # Parse: column_name TYPE [constraints...]
    # Match: identifier (possibly quoted with spaces), then type, then rest
    match = re.match(
        rf'^({_IDENT_PATTERN})\s+(\w+(?:\s*\([^)]*\))?)\s*(.*?)$',
        col_def,
        re.IGNORECASE | re.DOTALL
    )
    if not match:
        return None, None
    
    col_name = _strip_quotes(match.group(1).strip())
    type_str = match.group(2)
    constraints = match.group(3).upper()
    
    sql_type = parse_sql_type(type_str)
    nullable = "NOT NULL" not in constraints
    is_pk = "PRIMARY KEY" in constraints
    
    # Check for inline REFERENCES
    fk = None
    ref_match = re.search(
        r'REFERENCES\s+[`"\[\']?(\w+)[`"\]\']?\s*\(\s*[`"\[\']?(\w+)[`"\]\']?\s*\)',
        col_def,
        re.IGNORECASE
    )
    if ref_match:
        fk = ForeignKey(
            from_table=table_name,
            from_columns=(col_name,),
            to_table=_strip_quotes(ref_match.group(1)),
            to_columns=(_strip_quotes(ref_match.group(2)),),
        )
    
    # Extract default value if present
    default = None
    default_match = re.search(r'DEFAULT\s+([^\s,]+)', constraints, re.IGNORECASE)
    if default_match:
        default = default_match.group(1)
    
    return Column(
        name=col_name,
        sql_type=sql_type,
        type_raw=type_str,
        nullable=nullable,
        is_primary_key=is_pk,
        default=default,
    ), fk


def _parse_table_constraint(constraint: str, table_name: str) -> Tuple[List[str], Optional[ForeignKey]]:
    """Parse a table-level constraint.
    
    Returns (primary_key_columns, optional ForeignKey)
    """
    constraint = constraint.strip()
    constraint_upper = constraint.upper()
    
    # PRIMARY KEY (col1, col2, ...)
    if "PRIMARY KEY" in constraint_upper:
        match = re.search(r'PRIMARY\s+KEY\s*\(\s*([^)]+)\s*\)', constraint, re.IGNORECASE)
        if match:
            cols = [_strip_quotes(c.strip()) for c in match.group(1).split(',')]
            return cols, None
    
    # FOREIGN KEY (col1, col2, ...) REFERENCES table(col1, col2, ...)
    if "FOREIGN KEY" in constraint_upper:
        match = re.search(
            r'FOREIGN\s+KEY\s*\(\s*([^)]+)\s*\)\s*REFERENCES\s+[`"\[\']?(\w+)[`"\]\']?\s*\(\s*([^)]+)\s*\)',
            constraint,
            re.IGNORECASE
        )
        if match:
            from_cols = tuple(_strip_quotes(c.strip()) for c in match.group(1).split(','))
            to_cols = tuple(_strip_quotes(c.strip()) for c in match.group(3).split(','))
            fk = ForeignKey(
                from_table=table_name,
                from_columns=from_cols,
                to_table=_strip_quotes(match.group(2)),
                to_columns=to_cols,
            )
            return [], fk
    
    return [], None


def parse_create_table(ddl: str) -> Tuple[Optional[Table], List[ForeignKey]]:
    """Parse a CREATE TABLE statement.
    
    Returns (Table, list of ForeignKeys)
    """
    ddl = ddl.strip()
    
    # Extract table name (supports quoted identifiers with spaces)
    table_match = re.search(
        rf'CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT_PATTERN})',
        ddl,
        re.IGNORECASE
    )
    if not table_match:
        return None, []
    
    table_name = _strip_quotes(table_match.group(1).strip())
    
    # Extract column definitions (between first ( and last ))
    paren_match = re.search(r'\((.*)\)', ddl, re.DOTALL)
    if not paren_match:
        return Table(name=table_name), []
    
    body = paren_match.group(1)
    
    # Split by comma, but respect parentheses (for types like DECIMAL(10,2))
    parts = []
    current = []
    paren_depth = 0
    for char in body:
        if char == '(':
            paren_depth += 1
            current.append(char)
        elif char == ')':
            paren_depth = max(0, paren_depth - 1)  # Guard against malformed DDL
            current.append(char)
        elif char == ',' and paren_depth == 0:
            parts.append(''.join(current).strip())
            current = []
        else:
            current.append(char)
    if current:
        parts.append(''.join(current).strip())
    
    table = Table(name=table_name)
    foreign_keys = []
    
    for part in parts:
        # Try as column definition
        col, fk = _parse_column_def(part, table_name)
        if col:
            table.columns[col.name] = col
            if col.is_primary_key:
                table.primary_key.append(col.name)
            if fk:
                foreign_keys.append(fk)
        else:
            # Try as table constraint
            pk_cols, fk = _parse_table_constraint(part, table_name)
            if pk_cols:
                table.primary_key.extend(pk_cols)
            if fk:
                foreign_keys.append(fk)
    
    return table, foreign_keys


def parse_ddl(ddl: str) -> SchemaGraph:
    """Parse complete DDL (multiple CREATE TABLE statements).
    
    Returns a SchemaGraph with all tables and foreign keys.
    """
    schema = SchemaGraph()
    
    # Split into individual statements
    # Handle: semicolons, GO keyword, or newlines before CREATE TABLE
    statements = re.split(r';\s*(?=CREATE)|;\s*$|GO\s+|\n(?=CREATE\s+TABLE)', ddl, flags=re.IGNORECASE)
    
    for stmt in statements:
        stmt = stmt.strip()
        if not stmt or 'CREATE TABLE' not in stmt.upper():
            continue
        
        table, fks = parse_create_table(stmt)
        if table:
            schema.add_table(table)
            for fk in fks:
                schema.add_foreign_key(fk)
            logger.debug("parsed table %s: %d columns, %d FKs", 
                        table.name, len(table.columns), len(fks))
    
    logger.info("parsed schema: %d tables, %d foreign keys",
               len(schema.tables), len(schema.foreign_keys))
    
    return schema


def parse_sqlite_schema(db_path: str) -> SchemaGraph:
    """Parse schema directly from SQLite database.

    First parses CREATE TABLE statements, then enriches the FK list with
    ``PRAGMA foreign_key_list(<table>)`` results. The PRAGMA is the canonical
    source for SQLite FK declarations: some DDL forms (multi-line, unusual
    quoting, table-level FOREIGN KEY clauses split across lines) defeat the
    string regex parser, but the engine itself always knows. We merge both
    sources and de-duplicate so we never lose an FK that either source can see.

    Args:
        db_path: Path to SQLite database file

    Returns:
        SchemaGraph with parsed tables and foreign keys

    Raises:
        sqlite3.Error: If database cannot be opened or read
    """
    import sqlite3

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Get all CREATE TABLE statements
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL")
        ddl_statements = [row[0] for row in cursor.fetchall()]

        # Get table names so we can enumerate PRAGMA foreign_key_list per table
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
        table_names = [row[0] for row in cursor.fetchall()]

        # Collect PRAGMA-declared FKs grouped by composite-key id
        # PRAGMA row layout: (id, seq, table, from, to, on_update, on_delete, match)
        # Rows that share (table, id) form a single composite FK.
        pragma_fks: List[ForeignKey] = []
        for tbl in table_names:
            grouped: Dict[int, List[Tuple[int, str, str, str]]] = {}
            quoted = tbl.replace('"', '""')
            try:
                rows = cursor.execute(f'PRAGMA foreign_key_list("{quoted}")').fetchall()
            except sqlite3.Error as e:
                logger.warning("PRAGMA foreign_key_list failed for %s: %s", tbl, e)
                continue
            for row in rows:
                # row: (id, seq, ref_table, from_col, to_col, on_update, on_delete, match)
                fk_id = row[0]
                seq = row[1]
                ref_table = row[2]
                from_col = row[3]
                to_col = row[4]
                if from_col is None:
                    # SQLite may return NULL to_col when implicit (PK reference);
                    # skip if from is also null/empty (malformed).
                    continue
                grouped.setdefault(fk_id, []).append((seq, ref_table, from_col, to_col or ""))
            for fk_id, parts in grouped.items():
                parts.sort(key=lambda p: p[0])  # order by seq
                ref_table = parts[0][1]
                from_cols = tuple(p[2] for p in parts)
                to_cols = tuple(p[3] for p in parts if p[3])
                if not to_cols:
                    # Implicit reference (to PK). Resolve from sqlite_master if
                    # we can; otherwise skip — we can't validate joins without
                    # knowing the target column.
                    continue
                if len(to_cols) != len(from_cols):
                    # Mixed implicit/explicit; ignore for safety.
                    continue
                pragma_fks.append(ForeignKey(
                    from_table=tbl,
                    from_columns=from_cols,
                    to_table=ref_table,
                    to_columns=to_cols,
                ))

        conn.close()
    except sqlite3.Error as e:
        logger.error("failed to read SQLite schema from %s: %s", db_path, e)
        raise

    # Parse combined DDL
    schema = parse_ddl("\n".join(ddl_statements))

    # Merge PRAGMA-derived FKs that the DDL parser missed.
    existing: Set[Tuple[str, Tuple[str, ...], str, Tuple[str, ...]]] = {
        (
            fk.from_table.lower(),
            tuple(c.lower() for c in fk.from_columns),
            fk.to_table.lower(),
            tuple(c.lower() for c in fk.to_columns),
        )
        for fk in schema.foreign_keys
    }
    added = 0
    for fk in pragma_fks:
        key = (
            fk.from_table.lower(),
            tuple(c.lower() for c in fk.from_columns),
            fk.to_table.lower(),
            tuple(c.lower() for c in fk.to_columns),
        )
        if key in existing:
            continue
        # Only add if both endpoints are tables we know about; otherwise the
        # FK is effectively dangling and would just confuse the validator.
        if schema.get_table(fk.from_table) is None or schema.get_table(fk.to_table) is None:
            continue
        schema.add_foreign_key(fk)
        existing.add(key)
        added += 1
    if added:
        logger.info("PRAGMA foreign_key_list: added %d FKs missed by DDL parser", added)

    return schema
