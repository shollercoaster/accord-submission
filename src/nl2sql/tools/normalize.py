from __future__ import annotations


import re
from typing import Dict, Iterable, List, Mapping, Optional, Union

from ..utils import normalize_whitespace


def normalize_sql(sql: str, dialect: str) -> str:
    cleaned = sql.strip()
    cleaned = re.sub(r"```sql|```", "", cleaned, flags=re.IGNORECASE)
    # Remove -- comments BEFORE collapsing whitespace (they extend to end of line)
    cleaned = re.sub(r"--[^\n]*\n?", " ", cleaned)
    cleaned = normalize_whitespace(cleaned)
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if dialect.lower() == "sqlite":
        cleaned = _normalize_sqlite(cleaned)
    return cleaned


def _normalize_sqlite(sql: str) -> str:
    sql = re.sub(r"\bSTRING_AGG\s*\(", "group_concat(", sql, flags=re.IGNORECASE)
    sql = re.sub(
        r"\bgroup_concat\s*\(\s*DISTINCT\s+([^,]+?),\s*[^\)]+\)",
        r"group_concat(DISTINCT \1)",
        sql,
        flags=re.IGNORECASE,
    )

    def _dateadd_repl(match: re.Match) -> str:
        unit = match.group("unit").lower()
        value = int(match.group("value"))
        expr = match.group("expr").strip()
        if unit == "week":
            days = value * 7
            modifier = f"{days:+d} days"
        elif unit == "day":
            modifier = f"{value:+d} days"
        elif unit == "month":
            modifier = f"{value:+d} months"
        elif unit == "year":
            modifier = f"{value:+d} years"
        else:
            return match.group(0)
        return f"date({expr}, '{modifier}')"

    sql = re.sub(
        r"\bDATEADD\s*\(\s*(?P<unit>\w+)\s*,\s*(?P<value>[-+]?\d+)\s*,\s*(?P<expr>[^\)]+)\)",
        _dateadd_repl,
        sql,
        flags=re.IGNORECASE,
    )

    sql = re.sub(
        r"\bWEEKOFYEAR\s*\(\s*([^\)]+)\)",
        r"CAST(strftime('%W', \1) AS INTEGER)",
        sql,
        flags=re.IGNORECASE,
    )

    sql = re.sub(
        r"\bYEAR\s*\(\s*([^\)]+)\)",
        r"CAST(strftime('%Y', \1) AS INTEGER)",
        sql,
        flags=re.IGNORECASE,
    )

    def _concat_repl(match: re.Match) -> str:
        args = match.group("args")
        parts = [part.strip() for part in args.split(",") if part.strip()]
        if len(parts) < 2:
            return match.group(0)
        return " || ".join(parts)

    sql = re.sub(
        r"\bCONCAT\s*\(\s*(?P<args>[^\)]+)\)",
        _concat_repl,
        sql,
        flags=re.IGNORECASE,
    )

    sql = re.sub(
        r"\bSUM\s*\(\s*([A-Za-z_][A-Za-z0-9_\.]+)\s*\+\s*([A-Za-z_][A-Za-z0-9_\.]+)\s*\)",
        r"SUM(COALESCE(\1, 0) + COALESCE(\2, 0))",
        sql,
        flags=re.IGNORECASE,
    )

    return sql


# ---------------------------------------------------------------------------
# Compact-date (YYYYMM / YYYYMMDD) predicate rewrites
# ---------------------------------------------------------------------------
#
# When a TEXT column stores values like '201308' (YYYYMM), generators sometimes
# emit predicates that work for ISO dates instead:
#
#   strftime('%Y', col) = '2013'
#   col BETWEEN date('2013-08-01') AND date('2013-11-30')
#
# strftime() and date() return NULL on '201308', so the predicate matches no
# rows. The helpers below rewrite such predicates into the equivalent SUBSTR /
# direct-comparison form when the caller knows the affected columns.
#
# This is intentionally NOT wired into ``normalize_sql`` by default because
# callers further upstream (generator/exec) lack schema/evidence context. The
# spec builder and CTE planner can call this helper directly when they know a
# YYYYMM column is in play.


# Unnamed groups so the literal can appear multiple times in a single regex
# (e.g. inside a BETWEEN ... AND ... pattern) without collisions.
_ISO_DATE_LITERAL = r"['\"](\d{4})-(\d{2})-(\d{2})['\"]"


# Ordered most-specific-first so YYYYMMDD wins over YYYYMM when both match.
# (No sample matches both since they have different lengths, but order keeps
# the labels unambiguous.)
_COMPACT_DATE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^\d{8}$"), "YYYYMMDD"),
    (re.compile(r"^\d{6}$"), "YYYYMM"),
    (re.compile(r"^\d{4}$"), "YYYY"),
)


def detect_compact_date_columns(
    column_samples: Optional[Mapping[str, Iterable[str]]],
) -> Dict[str, str]:
    """Return columns whose samples are all compact-date strings.

    A column qualifies if it has at least one non-null sample and **every**
    non-null sample matches the same compact-date pattern (``YYYY``,
    ``YYYYMM``, or ``YYYYMMDD``). Columns that mix compact dates with ISO
    strings (e.g., ``'2012-08-24 21:20:00'``) do not qualify, so callers can
    safely use the result with :func:`rewrite_compact_date_predicates`.

    Args:
        column_samples: Mapping of qualified column key (``table.col`` or
            bare ``col``) to a list of sampled values, as produced by the
            grounding agent. ``None`` or empty input returns ``{}``.

    Returns:
        Dict mapping each qualifying column key to its detected format label
        (``"YYYY"``, ``"YYYYMM"``, or ``"YYYYMMDD"``).
    """
    if not column_samples:
        return {}

    detected: Dict[str, str] = {}
    for key, raw_samples in column_samples.items():
        if not key:
            continue
        # Filter out None / empty-string samples; keep textual representation.
        non_null: List[str] = []
        for value in raw_samples or []:
            if value is None:
                continue
            text = str(value).strip()
            if not text or text.lower() == "none":
                continue
            non_null.append(text)
        if not non_null:
            continue
        # Every non-null sample must match the SAME pattern. We pick the
        # first pattern that matches all samples.
        for pattern, label in _COMPACT_DATE_PATTERNS:
            if all(pattern.match(s) for s in non_null):
                detected[key] = label
                break
    return detected


def _column_match(col_token: str, target: str) -> bool:
    """Match identifiers tolerating ``alias.col`` and case-insensitivity."""
    token = col_token.strip().rsplit(".", 1)[-1].lower()
    return token == target.rsplit(".", 1)[-1].lower()


def rewrite_compact_date_predicates(
    sql: str,
    yyyymm_columns: Union[Iterable[str], Mapping[str, str]],
) -> str:
    """Rewrite ISO/strftime predicates against compact-date string columns.

    ``yyyymm_columns`` is either:

    * a mapping ``{"table.col": "YYYY"|"YYYYMM"|"YYYYMMDD", ...}`` as produced
      by :func:`detect_compact_date_columns`, OR
    * a plain iterable of column names (qualified ``table.col`` or bare). For
      back-compatibility, plain iterables are treated as ``"YYYYMM"`` columns.

    For each such column, rewrites (format-driven; only emit a SUBSTR slice
    that exists in the column's format):

    * ``strftime('%Y', <col>) <op> 'YYYY'``     → ``SUBSTR(<col>, 1, 4) <op> 'YYYY'``
      (all formats — YYYY/YYYYMM/YYYYMMDD)
    * ``strftime('%m', <col>) <op> 'MM'``       → ``SUBSTR(<col>, 5, 2) <op> 'MM'``
      (YYYYMM and YYYYMMDD only)
    * ``strftime('%d', <col>) <op> 'DD'``       → ``SUBSTR(<col>, 7, 2) <op> 'DD'``
      (YYYYMMDD only)
    * ``strftime('%Y-%m', <col>) <op> 'YYYY-MM'`` → ``<col> <op> 'YYYYMM'``
      (YYYYMM and YYYYMMDD; equality form rewrites the whole predicate to a
      direct compact-string comparison)
    * ``<col> BETWEEN date('YYYY-MM-DD') AND date('YYYY-MM-DD')``
        →  ``<col> BETWEEN 'YYYYMM' AND 'YYYYMM'`` (YYYYMM/YYYYMMDD)
    * ``<col> BETWEEN 'YYYY-MM-DD' AND 'YYYY-MM-DD'``
        →  ``<col> BETWEEN 'YYYYMM' AND 'YYYYMM'`` (YYYYMM/YYYYMMDD)
    * ``<col> <op> date('YYYY-MM-DD')`` (and ``<``, ``<=``, ``>``, ``>=``)
        →  ``<col> <op> 'YYYYMM'`` (YYYYMM/YYYYMMDD)

    Returns the rewritten SQL. Columns that don't appear are left alone.
    """
    if not yyyymm_columns:
        return sql

    # Normalize input to a {column: format_label} mapping.
    targets: Dict[str, str] = {}
    if isinstance(yyyymm_columns, Mapping):
        for key, label in yyyymm_columns.items():
            if key:
                targets[key] = str(label or "YYYYMM").upper()
    else:
        for key in yyyymm_columns:
            if key:
                targets[key] = "YYYYMM"
    if not targets:
        return sql

    out = sql
    for target, fmt in targets.items():
        bare = target.rsplit(".", 1)[-1]
        col_pat = rf"(?:[A-Za-z_][\w]*\.)?{re.escape(bare)}"

        # strftime('%Y', col) <op> 'YYYY' → SUBSTR(col, 1, 4) <op> 'YYYY'
        # Valid for YYYY, YYYYMM, and YYYYMMDD (year always at position 1..4).
        out = re.sub(
            rf"\bstrftime\s*\(\s*'%Y'\s*,\s*({col_pat})\s*\)\s*(=|<>|!=)\s*'(\d{{4}})'",
            lambda m: f"SUBSTR({m.group(1)}, 1, 4) {m.group(2)} '{m.group(3)}'",
            out,
            flags=re.IGNORECASE,
        )

        # strftime('%m', col) <op> 'MM' → SUBSTR(col, 5, 2) <op> 'MM'
        # Only meaningful when the column carries a month (YYYYMM/YYYYMMDD).
        if fmt in ("YYYYMM", "YYYYMMDD"):
            out = re.sub(
                rf"\bstrftime\s*\(\s*'%m'\s*,\s*({col_pat})\s*\)\s*(=|<>|!=)\s*'(\d{{2}})'",
                lambda m: f"SUBSTR({m.group(1)}, 5, 2) {m.group(2)} '{m.group(3)}'",
                out,
                flags=re.IGNORECASE,
            )
            # Bare strftime('%m', col) without an immediate comparison literal
            # (e.g. used in SELECT projections, GROUP BY, ORDER BY).
            out = re.sub(
                rf"\bstrftime\s*\(\s*'%m'\s*,\s*({col_pat})\s*\)",
                lambda m: f"SUBSTR({m.group(1)}, 5, 2)",
                out,
                flags=re.IGNORECASE,
            )

        # strftime('%d', col) <op> 'DD' → SUBSTR(col, 7, 2) <op> 'DD'
        # Only meaningful for YYYYMMDD (day at positions 7..8).
        if fmt == "YYYYMMDD":
            out = re.sub(
                rf"\bstrftime\s*\(\s*'%d'\s*,\s*({col_pat})\s*\)\s*(=|<>|!=)\s*'(\d{{2}})'",
                lambda m: f"SUBSTR({m.group(1)}, 7, 2) {m.group(2)} '{m.group(3)}'",
                out,
                flags=re.IGNORECASE,
            )
            out = re.sub(
                rf"\bstrftime\s*\(\s*'%d'\s*,\s*({col_pat})\s*\)",
                lambda m: f"SUBSTR({m.group(1)}, 7, 2)",
                out,
                flags=re.IGNORECASE,
            )

        # Bare strftime('%Y', col) projection → SUBSTR(col, 1, 4)
        # (Run after the equality-rewrite so we don't double-replace it.)
        out = re.sub(
            rf"\bstrftime\s*\(\s*'%Y'\s*,\s*({col_pat})\s*\)",
            lambda m: f"SUBSTR({m.group(1)}, 1, 4)",
            out,
            flags=re.IGNORECASE,
        )

        if fmt in ("YYYYMM", "YYYYMMDD"):
            # Prefer the simpler equality rewrite:
            # strftime('%Y-%m', col) <op> 'YYYY-MM' → col <op> 'YYYYMM'
            # (drop the dash; for YYYYMMDD this still compares the YYYYMM
            # prefix because we only do it when the LHS is the strftime call.)
            out = re.sub(
                rf"\bstrftime\s*\(\s*'%Y-%m'\s*,\s*({col_pat})\s*\)\s*(=|<>|!=)\s*'(\d{{4}})-(\d{{2}})'",
                lambda m: (
                    f"SUBSTR({m.group(1)}, 1, 6) {m.group(2)} '{m.group(3)}{m.group(4)}'"
                    if fmt == "YYYYMMDD"
                    else f"{m.group(1)} {m.group(2)} '{m.group(3)}{m.group(4)}'"
                ),
                out,
                flags=re.IGNORECASE,
            )
            # Bare strftime('%Y-%m', col) projection → SUBSTR(col, 1, 4) || '-' || SUBSTR(col, 5, 2)
            out = re.sub(
                rf"\bstrftime\s*\(\s*'%Y-%m'\s*,\s*({col_pat})\s*\)",
                lambda m: (
                    f"SUBSTR({m.group(1)}, 1, 4) || '-' || SUBSTR({m.group(1)}, 5, 2)"
                ),
                out,
                flags=re.IGNORECASE,
            )

        # ISO-date predicate rewrites only make sense for columns that carry a
        # full month (YYYYMM/YYYYMMDD). A pure YYYY column has nothing to
        # compare against an ISO date.
        if fmt in ("YYYYMM", "YYYYMMDD"):
            # col BETWEEN date('YYYY-MM-DD') AND date('YYYY-MM-DD')
            # col BETWEEN 'YYYY-MM-DD' AND 'YYYY-MM-DD'
            date_lit = rf"(?:date\s*\(\s*{_ISO_DATE_LITERAL}\s*\)|{_ISO_DATE_LITERAL})"
            between_re = re.compile(
                rf"({col_pat})\s+BETWEEN\s+{date_lit}\s+AND\s+{date_lit}",
                re.IGNORECASE,
            )

            def _between_repl(m: re.Match) -> str:
                col_ref = m.group(1)
                # nums = (col, lo_y, lo_m, lo_d, lo_y2, lo_m2, lo_d2,
                #             hi_y, hi_m, hi_d, hi_y2, hi_m2, hi_d2)
                nums = m.groups()
                lo_y = nums[1] or nums[4]
                lo_m = nums[2] or nums[5]
                lo_d = nums[3] or nums[6]
                hi_y = nums[7] or nums[10]
                hi_m = nums[8] or nums[11]
                hi_d = nums[9] or nums[12]
                if not (lo_y and lo_m and hi_y and hi_m):
                    return m.group(0)
                if fmt == "YYYYMMDD" and lo_d and hi_d:
                    return (
                        f"{col_ref} BETWEEN '{lo_y}{lo_m}{lo_d}' "
                        f"AND '{hi_y}{hi_m}{hi_d}'"
                    )
                return f"{col_ref} BETWEEN '{lo_y}{lo_m}' AND '{hi_y}{hi_m}'"

            out = between_re.sub(_between_repl, out)

            # col <op> date('YYYY-MM-DD') → col <op> 'YYYYMM' (or 'YYYYMMDD')
            def _cmp_repl(m: re.Match) -> str:
                col_ref = m.group(1)
                op = m.group(2)
                y, mo, d = m.group(3), m.group(4), m.group(5)
                if fmt == "YYYYMMDD":
                    return f"{col_ref} {op} '{y}{mo}{d}'"
                return f"{col_ref} {op} '{y}{mo}'"

            out = re.sub(
                rf"({col_pat})\s*(=|<>|!=|<=|>=|<|>)\s*date\s*\(\s*{_ISO_DATE_LITERAL}\s*\)",
                _cmp_repl,
                out,
                flags=re.IGNORECASE,
            )

    return out
