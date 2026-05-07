"""Generic parser for BIRD-style ``evidence`` / ``external_knowledge`` strings.

This module operates purely on whatever evidence text is supplied for a task.
It contains **no** dataset-specific table names, column names, values, or
example phrases. All matching is driven by:

  * the schema (real table / column names from the SchemaIndex), and
  * a small grammar of generic English patterns that name table/column/value
    relationships ("X refers to 'Y'", "value V in column C", etc.).

The primary use is to enforce evidence-named tables and values as hard
constraints in the schema linker and downstream spec/generator stages, so the
LLM cannot silently ignore an authoritative hint.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Table / column extraction
# ---------------------------------------------------------------------------


_NON_WORD = re.compile(r"\W+")


def _word_boundary_search(text: str, needle: str) -> bool:
    """Return True iff ``needle`` appears in ``text`` at word boundaries.

    Case-insensitive. ``needle`` is treated as a literal token whose internal
    characters may include underscores or digits; surrounding characters must
    not be word characters.
    """
    if not needle:
        return False
    pattern = r"(?<![A-Za-z0-9_])" + re.escape(needle) + r"(?![A-Za-z0-9_])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def extract_referenced_tables(
    evidence_text: str,
    schema_tables: List[str],
) -> List[str]:
    """Return schema tables that appear (word-boundary, case-insensitive) in evidence.

    The function is purely lexical: a table name is considered referenced if
    its identifier appears as a standalone token in the evidence text. No
    dataset-specific names are hardcoded.

    Order of returned tables matches the order they appear in ``schema_tables``
    so output is deterministic regardless of evidence wording.
    """
    if not evidence_text or not schema_tables:
        return []

    found: List[str] = []
    seen: set[str] = set()
    for table in schema_tables:
        if table in seen:
            continue
        if _word_boundary_search(evidence_text, table):
            found.append(table)
            seen.add(table)
    return found


def extract_referenced_columns(
    evidence_text: str,
    schema_columns: Dict[str, List[str]],
) -> Dict[str, List[str]]:
    """Return ``{table: [columns]}`` for columns named in evidence.

    A column is considered referenced when the column identifier appears as a
    standalone token in the evidence text. To avoid false positives from
    extremely common column names (e.g., ``id``, ``name``) we require that
    either:

      * the column name length is >= 4 characters, or
      * the column appears qualified with its table name (``table.col``,
        ``table column``, or ``column of table``) somewhere in the text.

    The returned mapping only contains tables that have at least one column
    match. Tables with zero matches are omitted entirely.
    """
    if not evidence_text or not schema_columns:
        return {}

    result: Dict[str, List[str]] = {}
    for table, columns in schema_columns.items():
        matches: List[str] = []
        for col in columns:
            if col in matches:
                continue
            if len(col) >= 4:
                if _word_boundary_search(evidence_text, col):
                    matches.append(col)
                    continue
            # For short names, require qualified mention.
            qualified_patterns = [
                rf"{re.escape(table)}\.{re.escape(col)}",
                rf"{re.escape(table)}\s+{re.escape(col)}",
                rf"{re.escape(col)}\s+of\s+{re.escape(table)}",
                rf"{re.escape(col)}\s+in\s+{re.escape(table)}",
            ]
            for pat in qualified_patterns:
                if re.search(pat, evidence_text, flags=re.IGNORECASE):
                    matches.append(col)
                    break
        if matches:
            result[table] = matches
    return result


# ---------------------------------------------------------------------------
# Value mapping extraction
# ---------------------------------------------------------------------------


# A literal in evidence is any single- or double-quoted string, or an
# all-caps short token (e.g., country/currency codes). We extract the inner
# value without the quotes.
_QUOTED = r"(?:'([^']{1,80})'|\"([^\"]{1,80})\")"

# Identifier candidates for column/table hints (allow dotted form table.column)
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_DOTTED = rf"{_IDENT}(?:\.{_IDENT})?"


# Pattern set. Each pattern captures ``natural_phrase``, ``hint`` (column or
# table), and ``literal_value`` in some order; we normalise after matching.
#
# The patterns are intentionally small and general. They match common ways
# evidence text expresses "natural-language phrase X corresponds to literal
# value Y in column/table Z":
#
#   1. "X refers to 'Y'"
#   2. "X means 'Y'"
#   3. "X can be represented as 'Y'"           (optionally "in <hint>")
#   4. "X is encoded as 'Y' in <hint>"
#   5. "<hint> value of 'Y' [means|refers to|represents] X"
#   6. "value 'Y' in <hint> [means|represents] X"
#   7. "<hint> = 'Y' [for|when] X"
#   8. "X: 'Y'"  — colon assignment, hint optional via "in <hint>"
#
# Patterns deliberately avoid hardcoding any dataset-specific words.
_PATTERNS: List[Tuple[re.Pattern[str], Tuple[str, str, str]]] = [
    # 1. X refers to 'Y' [in HINT]
    (
        re.compile(
            rf"(?P<phrase>[A-Za-z][\w \-]*?)\s+refers?\s+to\s+{_QUOTED}"
            rf"(?:\s+in\s+(?:the\s+)?(?P<hint>{_DOTTED}))?",
            re.IGNORECASE,
        ),
        ("phrase", "hint", "value"),
    ),
    # 2. X means 'Y' [in HINT]
    (
        re.compile(
            rf"(?P<phrase>[A-Za-z][\w \-]*?)\s+means?\s+{_QUOTED}"
            rf"(?:\s+in\s+(?:the\s+)?(?P<hint>{_DOTTED}))?",
            re.IGNORECASE,
        ),
        ("phrase", "hint", "value"),
    ),
    # 3. X (can be|is) (represented|encoded|stored|written|coded) as 'Y' [in HINT]
    (
        re.compile(
            rf"(?P<phrase>[A-Za-z][\w \-]*?)\s+"
            rf"(?:can\s+be|is|are|should\s+be)\s+"
            rf"(?:represented|encoded|stored|written|coded|denoted|expressed)\s+as\s+{_QUOTED}"
            rf"(?:\s+in\s+(?:the\s+)?(?P<hint>{_DOTTED}))?",
            re.IGNORECASE,
        ),
        ("phrase", "hint", "value"),
    ),
    # 4. (the) HINT (value|column|field) (is|=|of) 'Y' (for|when|means) X
    (
        re.compile(
            rf"(?:the\s+)?(?P<hint>{_DOTTED})\s+"
            rf"(?:value|column|field|code)?\s*"
            rf"(?:is|=|of|for)\s+{_QUOTED}"
            rf"(?:\s+(?:for|when|means|represents|refers\s+to|=)\s+(?P<phrase>[A-Za-z][\w \-]*))?",
            re.IGNORECASE,
        ),
        ("phrase", "hint", "value"),
    ),
    # 5. value 'Y' in HINT (means|represents|refers to|=) X
    (
        re.compile(
            rf"value\s+{_QUOTED}\s+in\s+(?:the\s+)?(?P<hint>{_DOTTED})\s+"
            rf"(?:means|represents|refers\s+to|=|is)\s+(?P<phrase>[A-Za-z][\w \-]*)",
            re.IGNORECASE,
        ),
        ("phrase", "hint", "value"),
    ),
    # 6. X: 'Y' [in HINT]
    (
        re.compile(
            rf"(?P<phrase>[A-Za-z][\w \-]{{2,}}?)\s*[:=]\s*{_QUOTED}"
            rf"(?:\s+in\s+(?:the\s+)?(?P<hint>{_DOTTED}))?",
            re.IGNORECASE,
        ),
        ("phrase", "hint", "value"),
    ),
    # 7. HINT (value|column|field) [is|=] 'Y' (which|that) (means|represents|refers to) X
    (
        re.compile(
            rf"(?P<hint>{_DOTTED})\s+(?:value|column|field|code)\s+"
            rf"(?:is|=|of)\s+{_QUOTED}"
            rf"(?:\s+(?:which|that)\s+(?:means|represents|refers\s+to)\s+(?P<phrase>[A-Za-z][\w \-]*))?",
            re.IGNORECASE,
        ),
        ("phrase", "hint", "value"),
    ),
    # 8. <descriptor> 'Y' (represents|means|stands for|denotes|refers to) <phrase>
    #    [in HINT]
    #
    # Captures sentences like "The country code 'XX' represents Foobar in
    # country_code". Here the literal value is asserted up front and the
    # phrase follows. The descriptor (``country code`` etc.) is discarded —
    # it is not the column hint; the trailing ``in HINT`` is.
    (
        re.compile(
            rf"(?:[A-Za-z][\w \-]{{0,40}}?\s+)?{_QUOTED}\s+"
            rf"(?:represents|means|stands\s+for|denotes|refers\s+to|indicates)\s+"
            rf"(?P<phrase>[A-Za-z][\w \-]*?)"
            rf"(?:\s+in\s+(?:the\s+)?(?P<hint>{_DOTTED}))?"
            rf"(?:[.,;]|$)",
            re.IGNORECASE,
        ),
        ("phrase", "hint", "value"),
    ),
]


# Stop words that, if found at the leading edge of a captured "phrase", cause
# us to drop the match — these are filler words (not a real natural phrase).
_PHRASE_STOPWORDS = frozenset({
    "the", "a", "an", "this", "that", "these", "those", "it", "its",
    "and", "or", "but", "to", "of", "in", "on", "for", "by", "with", "as",
    "is", "are", "was", "were", "be", "been", "being",
})


def _clean_phrase(raw: str) -> str:
    cleaned = raw.strip().strip(",.;:")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _phrase_is_meaningful(phrase: str) -> bool:
    if not phrase or len(phrase) < 2:
        return False
    tokens = phrase.lower().split()
    if not tokens:
        return False
    # Reject if every token is a stopword.
    return not all(tok in _PHRASE_STOPWORDS for tok in tokens)


def _value_from_match(match: re.Match[str]) -> str:
    # Quoted captures are alternates — find the non-empty one.
    for grp in match.groups():
        if grp is None:
            continue
    # Iterate pairs after named groups
    g = match.groupdict()
    for key, val in g.items():
        if key in ("phrase", "hint"):
            continue
    # Locate the quoted value across the unnamed groups
    # The pattern uses a non-capturing _QUOTED with two inner groups.
    # match.groups() returns all groups; positional ones are quoted.
    raw_groups = match.groups()
    for grp in raw_groups:
        if grp is None:
            continue
        # Skip if matches the named phrase / hint (we'll exclude by checking)
        if grp == g.get("phrase") or grp == g.get("hint"):
            continue
        return grp
    return ""


def extract_value_mappings(evidence_text: str) -> List[Tuple[str, str, str]]:
    """Return ``[(natural_phrase, column_or_table_hint, literal_value), ...]``.

    Parses generic patterns of the form "X (refers to|means|is encoded as)
    'Y' [in HINT]" and similar variants. ``hint`` may be empty when the
    evidence does not name a column or table; callers should treat it as a
    soft hint rather than a hard target.

    No dataset-specific phrases or values are hardcoded. The function uses
    only structural English patterns and quote-delimited literals.
    """
    if not evidence_text:
        return []

    results: List[Tuple[str, str, str]] = []
    seen: set[Tuple[str, str, str]] = set()

    for pattern, _ in _PATTERNS:
        for match in pattern.finditer(evidence_text):
            g = match.groupdict()
            phrase = _clean_phrase(g.get("phrase") or "")
            hint = _clean_phrase(g.get("hint") or "")
            value = _value_from_match(match)
            if not value:
                continue
            value = value.strip()
            if not value:
                continue

            if phrase and not _phrase_is_meaningful(phrase):
                phrase = ""
            # For pattern 6 (colon/equals), demand at least a hint OR a phrase
            # of length >= 3 to avoid noise like "Note: 'X'" or stray matches.
            if not phrase and not hint:
                continue

            triple = (phrase, hint, value)
            if triple in seen:
                continue
            seen.add(triple)
            results.append(triple)

    return results


_VALUE_MAPPING_NOTE = re.compile(
    r"value_mapping:\s+phrase=(?P<phrase>'[^']*'|\"[^\"]*\")\s+"
    r"hint=(?P<hint>'[^']*'|\"[^\"]*\")\s+"
    r"value=(?P<value>'[^']*'|\"[^\"]*\")"
)


def parse_value_mapping_notes(notes: List[str]) -> List[Tuple[str, str, str]]:
    """Inverse of the encoding used in ``grounding.ground_schema``.

    Reads ``value_mapping: phrase='X' hint='Y' value='Z'`` notes back into
    ``(phrase, hint, value)`` triples. Lines that do not match the format are
    skipped silently so that ``Evidence.notes`` can hold other text too.
    """
    out: List[Tuple[str, str, str]] = []
    for note in notes or []:
        m = _VALUE_MAPPING_NOTE.search(note)
        if not m:
            continue
        phrase = m.group("phrase")[1:-1]
        hint = m.group("hint")[1:-1]
        value = m.group("value")[1:-1]
        out.append((phrase, hint, value))
    return out


__all__ = [
    "extract_referenced_tables",
    "extract_referenced_columns",
    "extract_value_mappings",
    "parse_value_mapping_notes",
]
