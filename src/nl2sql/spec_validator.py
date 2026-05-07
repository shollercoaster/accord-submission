"""Unified Spec validation using schema-derived types.

This module replaces the heuristic-based grain_validator with actual
schema-derived validation. It combines:
- Type checking (column types, aggregation compatibility)
- JOIN validation (FK relationships)
- Grain inference (from PKs and GROUP BY)

Usage:
    from nl2sql.schema_types import parse_ddl
    from nl2sql.spec_validator import SpecValidator
    
    schema = parse_ddl(ddl_text)
    validator = SpecValidator(schema)
    result = validator.validate(spec)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import re

from .contracts import Spec, JoinSpec
from .schema_types import SchemaGraph
from .type_checker import TypeChecker
from .join_validator import JoinValidator

logger = logging.getLogger("nl2sql")


# ---------------------------------------------------------------------------
# Expression-reference extraction
# ---------------------------------------------------------------------------
#
# The validator needs to peer inside SQL expressions like
#   SUBSTR(t.col, 1, 4)
#   strftime('%Y', t.dt)
#   CAST(SUM(t.x) AS REAL) / COUNT(*)
#   AVG(t.col) / 12
# and pull out the column references they contain. The extractor below uses a
# tokenizer-friendly regex pass that:
#   - skips string literals (single- or double-quoted), so '%Y' or 'AS' inside
#     quotes never look like identifiers,
#   - recognises numeric literals,
#   - recognises identifier tokens, optionally with a single table-alias dot
#     prefix (t.col / mytable.col),
#   - filters out tokens that are SQL keywords, function names, or type names.
#
# The result is a list of (table_or_None, column) tuples.

# Identifiers: a leading letter or underscore followed by word chars.
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_QUALIFIED_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\.[A-Za-z_][A-Za-z_0-9]*")

# Tokenizer: matches strings, numbers, qualified idents, idents, or single
# punctuation chars. We process strings/numbers first so they're consumed
# whole (and ignored as identifier candidates).
_TOKEN_RE = re.compile(
    r"""
    (?P<sq>'(?:[^'\\]|\\.|'')*')          # single-quoted string ('a''b' or 'x')
    | (?P<dq>"(?:[^"\\]|\\.|"")*")        # double-quoted string
    | (?P<num>\d+(?:\.\d+)?)               # numeric literal
    | (?P<qid>[A-Za-z_][A-Za-z_0-9]*\.[A-Za-z_][A-Za-z_0-9]*)
    | (?P<id>[A-Za-z_][A-Za-z_0-9]*)
    | (?P<punct>[,\(\)\+\-\*/=<>!%])       # operator / separator
    | (?P<ws>\s+)                          # whitespace
    | (?P<other>.)                         # anything else (kept so .finditer doesn't stall)
    """,
    re.VERBOSE,
)

# Tokens that look like identifiers but aren't column references: SQL keywords,
# common function names, dialect-agnostic type keywords, and boolean literals.
# This list is intentionally generic; nothing benchmark-specific.
_NON_COLUMN_TOKENS: frozenset[str] = frozenset({
    # Keywords / clauses
    "SELECT", "FROM", "WHERE", "GROUP", "BY", "HAVING", "ORDER", "LIMIT",
    "OFFSET", "DISTINCT", "ALL", "AS", "ON", "USING", "AND", "OR", "NOT",
    "IN", "IS", "NULL", "BETWEEN", "LIKE", "ILIKE", "CASE", "WHEN", "THEN",
    "ELSE", "END", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "OUTER",
    "CROSS", "UNION", "INTERSECT", "EXCEPT", "WITH", "RECURSIVE",
    "ASC", "DESC", "NULLS", "FIRST", "LAST", "TRUE", "FALSE", "EXISTS",
    "ANY", "SOME", "INTERVAL", "CAST", "CONVERT", "OVER", "PARTITION",
    "FILTER", "WITHIN", "ROWS", "RANGE", "UNBOUNDED", "PRECEDING",
    "FOLLOWING", "CURRENT", "ROW",
    # Aggregations / scalar functions
    "COUNT", "SUM", "AVG", "MIN", "MAX", "GROUP_CONCAT", "STRING_AGG",
    "ARRAY_AGG", "LISTAGG", "MEDIAN", "STDDEV", "VARIANCE",
    "ABS", "ROUND", "CEIL", "CEILING", "FLOOR", "POWER", "POW", "SQRT",
    "EXP", "LOG", "LN", "MOD", "SIGN", "TRUNC", "TRUNCATE",
    "COALESCE", "IFNULL", "ISNULL", "NULLIF", "GREATEST", "LEAST", "IIF",
    "LENGTH", "LEN", "CHAR_LENGTH", "CHARACTER_LENGTH", "OCTET_LENGTH",
    "LOWER", "UPPER", "TRIM", "LTRIM", "RTRIM", "REPLACE", "SUBSTR",
    "SUBSTRING", "INSTR", "POSITION", "LEFT", "RIGHT", "CONCAT",
    "CONCAT_WS", "REPEAT", "REVERSE", "PRINTF", "FORMAT",
    "DATE", "TIME", "DATETIME", "TIMESTAMP", "STRFTIME", "JULIANDAY",
    "STR_TO_DATE", "DATE_FORMAT", "DATE_TRUNC", "DATE_PART", "EXTRACT",
    "DATEADD", "DATEDIFF", "DATE_ADD", "DATE_SUB", "TIMESTAMPDIFF",
    "NOW", "CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP", "GETDATE",
    "YEAR", "MONTH", "DAY", "HOUR", "MINUTE", "SECOND", "WEEK", "QUARTER",
    "ROW_NUMBER", "RANK", "DENSE_RANK", "PERCENT_RANK", "CUME_DIST",
    "NTILE", "LAG", "LEAD", "FIRST_VALUE", "LAST_VALUE", "NTH_VALUE",
    # Type names
    "INT", "INTEGER", "SMALLINT", "BIGINT", "TINYINT", "MEDIUMINT",
    "FLOAT", "DOUBLE", "REAL", "DECIMAL", "NUMERIC", "NUMBER",
    "CHAR", "VARCHAR", "TEXT", "NCHAR", "NVARCHAR", "STRING", "CLOB",
    "BOOL", "BOOLEAN", "BLOB", "BINARY", "VARBINARY", "BYTEA",
    "JSON", "JSONB", "SERIAL", "BIGSERIAL", "TIMESTAMPTZ",
})


def _extract_column_refs(expr: str) -> List[Tuple[Optional[str], str]]:
    """Return all column references inside a SQL expression.

    Each reference is a ``(table_or_None, column)`` tuple. Qualified
    references like ``t.col`` come out as ``("t", "col")``; bare ones like
    ``col`` come out as ``(None, "col")``. The extractor:

    * skips string literals so quoted things like ``'%Y'`` or ``'AS'`` aren't
      mistaken for identifiers,
    * skips numeric literals,
    * skips SQL keywords and well-known function names (so ``SUBSTR``,
      ``CAST``, ``AS``, ``DISTINCT`` are filtered out),
    * preserves duplicates so callers can report each occurrence if desired.

    Examples:
        >>> _extract_column_refs("SUBSTR(t.col, 1, 4)")
        [('t', 'col')]
        >>> _extract_column_refs("strftime('%Y', t.dt)")
        [('t', 'dt')]
        >>> _extract_column_refs("CAST(SUM(t.x) AS REAL) / COUNT(*)")
        [('t', 'x')]
        >>> _extract_column_refs("COUNT(*)")
        []
    """
    refs: List[Tuple[Optional[str], str]] = []
    if not expr:
        return refs
    for m in _TOKEN_RE.finditer(expr):
        kind = m.lastgroup
        if kind == "qid":
            tbl, col = m.group("qid").split(".", 1)
            refs.append((tbl, col))
        elif kind == "id":
            tok = m.group("id")
            if tok.upper() in _NON_COLUMN_TOKENS:
                continue
            refs.append((None, tok))
        # All other token kinds (strings, numbers, punct, whitespace) are skipped.
    return refs


@dataclass
class ValidationError:
    """A validation error with category."""
    message: str
    category: str  # "type", "join", "grain", "column"
    severity: str = "error"
    suggestion: Optional[str] = None


@dataclass
class Grain:
    """The grain (entity level) of a query result.
    
    Grain is determined by:
    - Primary keys in GROUP BY → one row per unique combination
    - If no GROUP BY with aggregation → scalar (single row)
    - If no GROUP BY, no aggregation → row-level grain of FROM tables
    """
    tables: Set[str] = field(default_factory=set)
    columns: Set[str] = field(default_factory=set)  # The actual PK/GROUP BY columns
    is_scalar: bool = False  # True if result is single row (aggregation without GROUP BY)
    is_row_level: bool = False  # True if no aggregation (preserves input rows)
    
    def __str__(self) -> str:
        if self.is_scalar:
            return "scalar"
        if self.is_row_level:
            return f"row-level({', '.join(sorted(self.tables))})"
        return f"grain({', '.join(sorted(self.columns))})"


@dataclass
class SpecValidationResult:
    """Complete validation result."""
    valid: bool
    errors: List[ValidationError] = field(default_factory=list)
    warnings: List[ValidationError] = field(default_factory=list)
    inferred_grain: Optional[Grain] = None
    suggested_joins: List[JoinSpec] = field(default_factory=list)


class SpecValidator:
    """Validates a Spec against a schema using real types."""

    def __init__(
        self,
        schema: SchemaGraph,
        column_samples: Optional[Dict[str, List[str]]] = None,
    ):
        self.schema = schema
        self.type_checker = TypeChecker(schema)
        self.join_validator = JoinValidator(schema)
        # Per-column sampled values keyed by qualified "table.column" (case-insensitive lookups).
        self.column_samples: Dict[str, List[str]] = {
            key.lower(): list(vals) for key, vals in (column_samples or {}).items()
        }
    
    def validate(self, spec: Spec) -> SpecValidationResult:
        """Validate a Spec completely.
        
        Checks:
        1. All referenced tables exist
        2. All referenced columns exist with correct types
        3. JOINs follow FK relationships
        4. Aggregations are on valid types
        5. Grain is consistent
        """
        errors: List[ValidationError] = []
        warnings: List[ValidationError] = []
        
        # 1. Validate tables exist
        table_errors = self._validate_tables(spec)
        errors.extend(table_errors)
        
        # 2. Validate columns exist and get context table
        context_table = spec.from_tables[0] if spec.from_tables else None
        col_errors = self._validate_columns(spec, context_table)
        errors.extend(col_errors)
        
        # 3. Validate JOINs
        join_result = self.join_validator.validate_spec_joins(spec)
        for je in join_result.errors:
            if je.severity == "error":
                errors.append(ValidationError(
                    message=je.message,
                    category="join",
                    suggestion=je.suggestion,
                ))
            else:
                warnings.append(ValidationError(
                    message=je.message,
                    category="join",
                    severity="warning",
                    suggestion=je.suggestion,
                ))
        
        # 4. Validate SELECT expressions (type checking)
        select_errors = self._validate_select(spec, context_table)
        errors.extend(select_errors)
        
        # 5. Validate WHERE filters (type checking)
        filter_errors = self._validate_filters(spec, context_table)
        errors.extend(filter_errors)
        
        # 6. Infer and validate grain
        grain = self._infer_grain(spec)
        grain_errors = self._validate_grain_consistency(spec, grain, context_table)
        errors.extend(grain_errors)
        
        # 7. Suggest missing JOINs if needed
        suggested_joins = self._suggest_missing_joins(spec)
        
        return SpecValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            inferred_grain=grain,
            suggested_joins=suggested_joins,
        )
    
    def _validate_tables(self, spec: Spec) -> List[ValidationError]:
        """Check all FROM tables exist."""
        errors = []
        for table in spec.from_tables:
            if self.schema.get_table(table) is None:
                errors.append(ValidationError(
                    message=f"Table '{table}' does not exist in schema",
                    category="table",
                ))
        for join in spec.joins:
            if self.schema.get_table(join.table) is None:
                errors.append(ValidationError(
                    message=f"JOIN table '{join.table}' does not exist in schema",
                    category="table",
                ))
        return errors
    
    def _validate_columns(self, spec: Spec, context_table: Optional[str]) -> List[ValidationError]:
        """Check all referenced columns exist.

        Handles three cases:
        1. Bare column references ("name", "t.col") -> direct schema lookup.
        2. Function/arithmetic expressions ("SUBSTR(t.col, 1, 4)",
           "CAST(SUM(t.x) AS REAL) / COUNT(*)") -> extract every column
           reference inside and validate each one.
        3. Identifier references in ORDER BY / GROUP BY that match an alias
           defined in SELECT (e.g. "SUM(t.x) AS total_x" then ORDER BY total_x)
           -> treated as valid downstream identifiers.
        """
        errors = []

        # SELECT aliases become valid identifiers downstream (ORDER BY / GROUP BY / HAVING).
        select_aliases: Set[str] = set()
        for expr in spec.select:
            if expr.alias:
                select_aliases.add(expr.alias.lower())
            # Also accept inline "X AS alias" syntax that some specs embed in column.
            for m in re.finditer(r"\bAS\s+([A-Za-z_][\w]*)\b", expr.column, re.IGNORECASE):
                select_aliases.add(m.group(1).lower())

        # SELECT expressions: validate every column reference inside the expression.
        for expr in spec.select:
            if expr.column == "*":
                continue
            for err in self._validate_expression_refs(
                expr.column, spec, context_table, select_aliases
            ):
                errors.append(err)

        # WHERE: filter LHS may itself be a function expression (e.g. SUBSTR(t.col, 1, 4)).
        for f in spec.where:
            for err in self._validate_expression_refs(
                f.column, spec, context_table, select_aliases
            ):
                errors.append(err)

        # GROUP BY: same treatment.
        for col in spec.group_by:
            for err in self._validate_expression_refs(
                col, spec, context_table, select_aliases
            ):
                errors.append(err)

        # ORDER BY: aliases are valid here.
        for o in spec.order_by:
            for err in self._validate_expression_refs(
                o.column, spec, context_table, select_aliases
            ):
                errors.append(err)

        # HAVING: aliases also valid.
        for f in spec.having:
            for err in self._validate_expression_refs(
                f.column, spec, context_table, select_aliases
            ):
                errors.append(err)

        return errors

    def _validate_expression_refs(
        self,
        expr: str,
        spec: Spec,
        context_table: Optional[str],
        select_aliases: Set[str],
    ) -> List[ValidationError]:
        """Validate every column reference contained in a SQL expression.

        For a bare reference like "t.col" or "name", checks the schema directly.
        For a function/arithmetic expression like "SUBSTR(t.col, 1, 4)",
        extracts the inner column references and validates each.

        Returns one ValidationError per missing reference. The error message
        cites the *outer* expression so users can locate it, but mentions the
        specific inner reference that's unknown.
        """
        if expr is None:
            return []
        text = str(expr).strip()
        if not text:
            return []

        # Whole-expression alias hit (e.g. ORDER BY total_x where total_x is a SELECT alias).
        if _IDENT_RE.fullmatch(text) and text.lower() in select_aliases:
            return []

        # Whole-expression bare column hit ("name" or "t.col"): fast path.
        if _IDENT_RE.fullmatch(text) or _QUALIFIED_IDENT_RE.fullmatch(text):
            if self._bare_column_exists(text, spec, context_table):
                return []
            # Fall through so we report a clean "not found in schema" error.

        refs = _extract_column_refs(text)
        if not refs:
            # Pure literal / star / function with no columns (e.g. COUNT(*), CURRENT_DATE).
            return []

        errors: List[ValidationError] = []
        for table_part, col_part in refs:
            # Aliases defined in SELECT count as valid identifiers.
            if table_part is None and col_part.lower() in select_aliases:
                continue
            ref = f"{table_part}.{col_part}" if table_part else col_part
            if not self._bare_column_exists(ref, spec, context_table):
                if ref == text:
                    msg = f"Column '{text}' not found in schema"
                else:
                    msg = f"Column '{ref}' (in expression '{text}') not found in schema"
                errors.append(ValidationError(message=msg, category="column"))
        return errors

    def _bare_column_exists(
        self,
        col: str,
        spec: Spec,
        context_table: Optional[str],
    ) -> bool:
        """Check whether a bare ``col`` or ``table.col`` reference resolves in the schema."""
        if col == "*":
            return True

        if "." in col:
            parts = col.split(".", 1)
            if self.schema.get_column(parts[0], parts[1]) is not None:
                return True
            # The table prefix might be a query-local alias rather than a real
            # table name; if any FROM/JOIN table has this column, accept it.
            all_tables = list(spec.from_tables) + [j.table for j in spec.joins]
            for table in all_tables:
                if self.schema.get_column(table, parts[1]) is not None:
                    return True
            return False

        # Unqualified: check context table first, then any FROM/JOIN table.
        if context_table and self.schema.get_column(context_table, col) is not None:
            return True
        all_tables = list(spec.from_tables) + [j.table for j in spec.joins]
        for table in all_tables:
            if self.schema.get_column(table, col) is not None:
                return True
        return False

    # Kept for backwards compatibility with any external callers.
    def _column_exists(self, col: str, spec: Spec, context_table: Optional[str]) -> bool:
        select_aliases = {expr.alias.lower() for expr in spec.select if expr.alias}
        return not self._validate_expression_refs(col, spec, None if context_table is None else context_table, select_aliases)
    
    def _validate_select(self, spec: Spec, context_table: Optional[str]) -> List[ValidationError]:
        """Validate SELECT expressions for type correctness."""
        errors = []
        
        for expr in spec.select:
            if expr.column == "*":
                continue
            
            # Build full expression
            full_expr = expr.column
            if expr.aggregation:
                full_expr = f"{expr.aggregation}({expr.column})"
            
            result = self.type_checker.validate_select_expr(full_expr, context_table)
            for te in result.errors:
                errors.append(ValidationError(
                    message=te.message,
                    category="type",
                ))
        
        return errors
    
    def _validate_filters(self, spec: Spec, context_table: Optional[str]) -> List[ValidationError]:
        """Validate WHERE filters for type correctness."""
        errors = []

        for f in spec.where:
            result = self.type_checker.validate_filter(f.column, f.op, f.value, context_table)
            for te in result.errors:
                errors.append(ValidationError(
                    message=te.message,
                    category="type",
                ))

            # Filter literal format check against sampled values.
            fmt_error = self._check_filter_format(f.column, f.op, f.value, spec, context_table)
            if fmt_error is not None:
                errors.append(fmt_error)

        return errors

    # ------------------------------------------------------------------
    # Sampled-value-based filter format detection
    # ------------------------------------------------------------------

    _COMPACT_DATE_FORMATS = (
        # (regex, label, length range it tolerates)
        (re.compile(r"^\d{6}$"), "YYYYMM"),
        (re.compile(r"^\d{8}$"), "YYYYMMDD"),
        (re.compile(r"^\d{4}$"), "YYYY"),
    )

    _ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?$")

    def _resolve_sample_key(
        self,
        column: str,
        spec: Spec,
        context_table: Optional[str],
    ) -> Optional[str]:
        """Find the qualified "table.column" key for sampled values, if any."""
        if not self.column_samples:
            return None
        if "." in column:
            key = column.lower()
            if key in self.column_samples:
                return key
            return None
        # Search in FROM/JOIN tables
        candidates: List[str] = []
        if context_table:
            candidates.append(context_table)
        candidates.extend(spec.from_tables)
        for j in spec.joins:
            candidates.append(j.table)
        for tbl in candidates:
            key = f"{tbl}.{column}".lower()
            if key in self.column_samples:
                return key
        return None

    def _detect_compact_date_format(self, samples: List[str]) -> Optional[str]:
        """If every sample matches the same compact date pattern, return its label."""
        if not samples:
            return None
        for pattern, label in self._COMPACT_DATE_FORMATS:
            if all(pattern.match(str(v)) for v in samples):
                return label
        return None

    def _looks_like_iso_date_predicate(self, op: str, value: str) -> bool:
        """Heuristically detect ISO-style date literals in a filter value."""
        if not value:
            return False
        text = value.strip()
        # date('YYYY-MM-DD'), datetime('YYYY-MM-DD ...')
        if re.search(r"\b(?:date|datetime)\s*\(\s*['\"]\d{4}-\d{2}-\d{2}", text, re.IGNORECASE):
            return True
        # Bare quoted ISO literal: '2013-08-01'
        for m in re.finditer(r"['\"]([^'\"]+)['\"]", text):
            if self._ISO_DATE_RE.match(m.group(1)):
                return True
        # BETWEEN <lo> AND <hi> with bare ISO literal lo/hi
        if op.upper() == "BETWEEN":
            parts = re.split(r"\s+AND\s+", text, flags=re.IGNORECASE, maxsplit=1)
            for part in parts:
                stripped = part.strip().strip("'\"")
                if self._ISO_DATE_RE.match(stripped):
                    return True
        return False

    def _looks_like_strftime_on_column(self, column: str) -> bool:
        """Detect predicates that wrap the column in strftime()/date()."""
        if not column:
            return False
        return bool(re.search(r"\b(?:strftime|date|datetime)\s*\(", column, re.IGNORECASE))

    def _check_filter_format(
        self,
        column: str,
        op: str,
        value: str,
        spec: Spec,
        context_table: Optional[str],
    ) -> Optional[ValidationError]:
        """Reject filters whose literal format doesn't match the column's sampled values.

        The most common failure mode is YYYYMM-string columns being filtered
        with ISO date('YYYY-MM-DD') literals or strftime('%Y', ...) wrappers.
        """
        if not self.column_samples:
            return None

        # Case A: column is bare (no function wrapper). Match against sampled values.
        bare_key = self._resolve_sample_key(column, spec, context_table)
        if bare_key is not None:
            samples = self.column_samples.get(bare_key, [])
            fmt = self._detect_compact_date_format(samples)
            if fmt is not None and self._looks_like_iso_date_predicate(op, value):
                bare_col = bare_key.split(".", 1)[1]
                shown = ", ".join(f"'{s}'" for s in samples[:3])
                return ValidationError(
                    message=(
                        f"Filter on '{column}' uses ISO date format but column stores "
                        f"{fmt} strings (samples: {shown}); rewrite as "
                        f"SUBSTR({bare_col}, 1, 4) = 'YYYY' or use a '{fmt}' literal."
                    ),
                    category="type",
                    suggestion=(
                        f"Replace ISO/strftime predicates with SUBSTR({bare_col}, 1, 4) = 'YYYY' "
                        f"or compare directly against {fmt} literals like '{samples[0]}'."
                    ),
                )

        # Case B: column is wrapped in strftime/date/datetime. If the inner
        # reference is to a YYYYMM-format column, that's the same bug.
        if self._looks_like_strftime_on_column(column):
            inner_match = re.search(r"\(([^,]+,)?\s*([A-Za-z_][\w\.]*)\s*\)?$", column)
            inner_col = inner_match.group(2) if inner_match else None
            if inner_col:
                inner_key = self._resolve_sample_key(inner_col, spec, context_table)
                if inner_key is not None:
                    samples = self.column_samples.get(inner_key, [])
                    fmt = self._detect_compact_date_format(samples)
                    if fmt is not None:
                        bare_col = inner_key.split(".", 1)[1]
                        shown = ", ".join(f"'{s}'" for s in samples[:3])
                        return ValidationError(
                            message=(
                                f"Filter wraps '{inner_col}' in strftime/date(), but it "
                                f"stores {fmt} strings (samples: {shown}); strftime expects "
                                f"ISO dates and will return NULL. Rewrite as "
                                f"SUBSTR({bare_col}, 1, 4) = 'YYYY' or compare to '{fmt}' literals."
                            ),
                            category="type",
                            suggestion=(
                                f"Use SUBSTR({bare_col}, 1, 4) = 'YYYY' (or 1, 6 for month) "
                                f"instead of strftime/date() on a {fmt} string column."
                            ),
                        )
        return None
    
    def _infer_grain(self, spec: Spec) -> Grain:
        """Infer the grain of the query result."""
        has_aggregation = any(expr.aggregation for expr in spec.select)
        
        if spec.group_by:
            # Grain is defined by GROUP BY columns
            return Grain(
                columns=set(spec.group_by),
                tables=set(col.split(".")[0] for col in spec.group_by if "." in col),
            )
        
        if has_aggregation:
            # Aggregation without GROUP BY → scalar
            return Grain(is_scalar=True)
        
        # No aggregation, no GROUP BY → row-level
        all_tables = set(spec.from_tables)
        for j in spec.joins:
            all_tables.add(j.table)
        
        return Grain(
            tables=all_tables,
            is_row_level=True,
        )
    
    def _validate_grain_consistency(
        self,
        spec: Spec,
        grain: Grain,
        context_table: Optional[str],
    ) -> List[ValidationError]:
        """Check that non-aggregated columns are consistent with grain."""
        errors = []
        
        has_aggregation = any(expr.aggregation for expr in spec.select)
        
        if not has_aggregation:
            return []  # No aggregation, no grain issues
        
        if grain.is_scalar:
            # Scalar grain: all columns must be aggregated
            for expr in spec.select:
                if not expr.aggregation and expr.column != "*":
                    errors.append(ValidationError(
                        message=f"Column '{expr.column}' must be aggregated or in GROUP BY (query has scalar grain)",
                        category="grain",
                        suggestion="Add to GROUP BY or wrap in aggregation",
                    ))
        else:
            # GROUP BY grain: non-aggregated columns must be in GROUP BY
            group_by_lower = {g.lower() for g in spec.group_by}
            
            for expr in spec.select:
                if expr.aggregation:
                    continue
                
                col = expr.column.lower()
                # Check if column or its simple name is in GROUP BY
                col_simple = col.split(".")[-1] if "." in col else col
                
                in_group_by = (
                    col in group_by_lower or
                    col_simple in group_by_lower or
                    any(col_simple == g.split(".")[-1].lower() for g in spec.group_by)
                )
                
                if not in_group_by and col != "*":
                    errors.append(ValidationError(
                        message=f"Column '{expr.column}' not in GROUP BY but query has aggregation",
                        category="grain",
                        suggestion=f"Add '{expr.column}' to GROUP BY or apply aggregation",
                    ))
        
        return errors
    
    def _suggest_missing_joins(self, spec: Spec) -> List[JoinSpec]:
        """Suggest JOINs for tables referenced but not joined."""
        if not spec.from_tables:
            return []
        
        # Find tables referenced in columns but not in FROM/JOIN
        referenced = set()
        for expr in spec.select:
            if "." in expr.column:
                referenced.add(expr.column.split(".")[0].lower())
        for f in spec.where:
            if "." in f.column:
                referenced.add(f.column.split(".")[0].lower())
        
        joined = {t.lower() for t in spec.from_tables}
        for j in spec.joins:
            joined.add(j.table.lower())
        
        missing = referenced - joined
        if not missing:
            return []
        
        return self.join_validator.suggest_joins(
            spec.from_tables[0],
            list(missing),
        )


def validate_spec(
    spec: Spec,
    schema: SchemaGraph,
    column_samples: Optional[Dict[str, List[str]]] = None,
) -> SpecValidationResult:
    """Convenience function to validate a Spec.

    ``column_samples`` is the per-column sample dict produced by the grounding
    agent; passing it enables filter-format checks against actual stored values
    (e.g., catching ISO-date literals against YYYYMM string columns).
    """
    validator = SpecValidator(schema, column_samples=column_samples)
    return validator.validate(spec)
