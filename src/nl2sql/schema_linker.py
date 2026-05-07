"""Hybrid schema linking: LLM-based + TF-IDF similarity.

Links question tokens to schema tables/columns using:
1. LLM structured output (primary, when available)
2. TF-IDF cosine similarity (fallback/augmentation)
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .llm import LLMClient
    from .model_registry import ModelRegistry
    from .schema_types import SchemaGraph
    from .tools.schema import SchemaIndex

logger = logging.getLogger("nl2sql")


@dataclass
class SchemaLinkingResult:
    """Result of schema linking."""
    required_tables: List[str] = field(default_factory=list)
    optional_tables: List[str] = field(default_factory=list)
    required_columns: List[str] = field(default_factory=list)
    value_mentions: List[str] = field(default_factory=list)
    join_paths: List[str] = field(default_factory=list)
    confidence: float = 0.0


def _tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric tokens."""
    return [t.lower() for t in re.findall(r"[a-zA-Z0-9]+", text) if len(t) > 1]


def _cosine_similarity(a: Counter, b: Counter) -> float:
    """Cosine similarity between two token counters."""
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _filter_known_schema_items(
    schema_index: "SchemaIndex",
    tables: List[str],
    columns: List[str],
) -> tuple[List[str], List[str]]:
    """Keep only tables and columns that exist in the schema index."""
    table_lookup = {table.lower(): table for table in schema_index.tables}
    column_lookup = {
        table.lower(): {column.lower(): column for column in columns}
        for table, columns in schema_index.tables.items()
    }

    filtered_tables: List[str] = []
    seen_tables: set[str] = set()
    for table in tables:
        canonical_table = table_lookup.get(table.lower())
        if canonical_table is None or canonical_table in seen_tables:
            continue
        filtered_tables.append(canonical_table)
        seen_tables.add(canonical_table)

    filtered_columns: List[str] = []
    seen_columns: set[str] = set()
    for column in columns:
        if "." not in column:
            continue
        table_name, col_name = column.split(".", 1)
        canonical_table = table_lookup.get(table_name.lower())
        if canonical_table is None:
            continue
        canonical_col = column_lookup.get(canonical_table.lower(), {}).get(col_name.lower())
        if canonical_col is None:
            continue
        canonical_ref = f"{canonical_table}.{canonical_col}"
        if canonical_ref in seen_columns:
            continue
        filtered_columns.append(canonical_ref)
        seen_columns.add(canonical_ref)

    return filtered_tables, filtered_columns


def _infer_join_paths(
    tables: List[str],
    schema_graph: Optional["SchemaGraph"],
) -> List[str]:
    """Infer direct FK paths between linked tables."""
    if schema_graph is None:
        return []

    selected = {table.lower(): table for table in tables}
    paths: List[str] = []
    for fk in schema_graph.foreign_keys:
        from_table = selected.get(fk.from_table.lower())
        to_table = selected.get(fk.to_table.lower())
        if from_table is None or to_table is None:
            continue
        paths.append(f"{from_table}.{fk.from_column} -> {to_table}.{fk.to_column}")

    return list(dict.fromkeys(paths))


def _tfidf_link(
    question: str,
    schema_index: "SchemaIndex",
    top_k: int = 8,
) -> SchemaLinkingResult:
    """TF-IDF based schema linking (no LLM needed)."""
    q_tokens = Counter(_tokenize(question))

    # Score each table by similarity to question
    table_scores: Dict[str, float] = {}
    col_scores: Dict[str, float] = {}
    for table_name, columns in schema_index.tables.items():
        # Build table document: table name + column names
        table_tokens = Counter(_tokenize(table_name))
        for col in columns:
            col_toks = _tokenize(col)
            table_tokens.update(col_toks)
            # Also score individual columns
            col_key = f"{table_name}.{col}"
            col_scores[col_key] = _cosine_similarity(q_tokens, Counter(col_toks))

        table_scores[table_name] = _cosine_similarity(q_tokens, table_tokens)

    # Sort tables by score
    sorted_tables = sorted(table_scores.items(), key=lambda x: x[1], reverse=True)
    required = [t for t, s in sorted_tables[:top_k] if s > 0.0]
    optional = [t for t, s in sorted_tables[top_k:top_k + 3] if s > 0.0]

    # Top columns
    sorted_cols = sorted(col_scores.items(), key=lambda x: x[1], reverse=True)
    top_cols = [c for c, s in sorted_cols[:20] if s > 0.1]

    avg_score = sum(s for _, s in sorted_tables[:top_k]) / max(len(sorted_tables[:top_k]), 1)

    return SchemaLinkingResult(
        required_tables=required,
        optional_tables=optional,
        required_columns=top_cols,
        confidence=min(avg_score * 2, 1.0),  # Scale up since cosine is typically low
    )


def _llm_link(
    question: str,
    schema_index: "SchemaIndex",
    complete_json,
    external_knowledge: Optional[str] = None,
) -> Optional[SchemaLinkingResult]:
    """LLM-based schema linking."""
    # Build compact schema listing
    schema_lines = []
    for table_name, columns in schema_index.tables.items():
        schema_lines.append(f"  {table_name}: {', '.join(columns)}")
    schema_text = "\n".join(schema_lines)

    knowledge_block = ""
    if external_knowledge:
        knowledge_block = (
            f"External knowledge (authoritative — names the relevant tables/columns when applicable):\n"
            f"{external_knowledge}\n\n"
            "Use the table and column names that appear in this knowledge whenever they match the question.\n\n"
        )

    disambiguation_hint = (
        "Disambiguation rule: when several tables share a similar column (e.g., a Date column), "
        "prefer the table whose name and column set best match the domain words of the question. "
        "For instance, a question about 'consumption' should ground to the table that has a "
        "Consumption column, while a question about 'transactions', 'amount', or 'price' should "
        "ground to the table that has those columns. Do not pick a table just because it shares one "
        "common column with the question.\n\n"
    )

    prompt = (
        "You are SchemaLinker. Given a question and database schema, identify which tables and columns "
        "are needed to answer the question.\n\n"
        + knowledge_block
        + disambiguation_hint
        + "Return JSON with keys:\n"
        '  "required_tables": ["table1", "table2"],\n'
        '  "optional_tables": ["table3"],\n'
        '  "required_columns": ["table1.col1", "table2.col2"],\n'
        '  "value_mentions": ["value1", "value2"],\n'
        '  "confidence": 0.9\n\n'
        f"Schema:\n{schema_text}\n\n"
        f"Question: {question}\n\n"
        "Return JSON only."
    )

    try:
        payload = complete_json(prompt)
        required_tables = [str(t) for t in payload.get("required_tables", [])]
        optional_tables = [str(t) for t in payload.get("optional_tables", [])]
        required_columns = [str(c) for c in payload.get("required_columns", [])]
        required_tables, required_columns = _filter_known_schema_items(
            schema_index,
            required_tables,
            required_columns,
        )
        optional_tables, _ = _filter_known_schema_items(schema_index, optional_tables, [])
        optional_tables = [t for t in optional_tables if t not in required_tables]
        return SchemaLinkingResult(
            required_tables=required_tables,
            optional_tables=optional_tables,
            required_columns=required_columns,
            value_mentions=[str(v) for v in payload.get("value_mentions", [])],
            confidence=float(payload.get("confidence", 0.5)),
        )
    except Exception as e:
        logger.debug("LLM schema linking failed: %s", e)
        return None


def link_schema(
    question: str,
    schema_index: "SchemaIndex",
    schema_graph: Optional["SchemaGraph"] = None,
    llm: Optional["LLMClient"] = None,
    registry: Optional["ModelRegistry"] = None,
    external_knowledge: Optional[str] = None,
) -> SchemaLinkingResult:
    """Hybrid schema linking combining LLM and TF-IDF approaches.

    Uses LLM when available, then unions with TF-IDF results for recall.
    When ``external_knowledge`` is provided (e.g., BIRD evidence), it is
    injected into the LLM prompt so the linker can use authoritative table
    and column references from the dataset instead of guessing.
    """
    # TF-IDF baseline (always run). The TF-IDF arm also benefits from
    # knowledge text since it often contains the right table/column names.
    tfidf_question = question
    if external_knowledge:
        tfidf_question = f"{question}\n{external_knowledge}"
    tfidf_result = _tfidf_link(tfidf_question, schema_index)

    # Try LLM linking
    complete_json = None
    if registry is not None:
        from .model_registry import ModelRole
        provider = registry.get_with_fallback(ModelRole.REASONER)
        complete_json = provider.complete_json
    elif llm is not None:
        complete_json = llm.complete_json

    if complete_json is not None:
        llm_result = _llm_link(
            question, schema_index, complete_json,
            external_knowledge=external_knowledge,
        )
        if llm_result is not None:
            # Union results: LLM primary, TF-IDF for recall
            all_required = list(dict.fromkeys(llm_result.required_tables + tfidf_result.required_tables))
            all_optional = list(dict.fromkeys(
                llm_result.optional_tables + tfidf_result.optional_tables
            ))
            # Remove tables that are already in required
            all_optional = [t for t in all_optional if t not in all_required]
            all_columns = list(dict.fromkeys(
                llm_result.required_columns + tfidf_result.required_columns
            ))
            join_paths = _infer_join_paths(all_required + all_optional, schema_graph)
            return SchemaLinkingResult(
                required_tables=all_required,
                optional_tables=all_optional,
                required_columns=all_columns,
                value_mentions=llm_result.value_mentions,
                join_paths=join_paths,
                confidence=max(llm_result.confidence, tfidf_result.confidence),
            )

    return SchemaLinkingResult(
        required_tables=tfidf_result.required_tables,
        optional_tables=tfidf_result.optional_tables,
        required_columns=tfidf_result.required_columns,
        value_mentions=tfidf_result.value_mentions,
        join_paths=_infer_join_paths(tfidf_result.required_tables + tfidf_result.optional_tables, schema_graph),
        confidence=tfidf_result.confidence,
    )
