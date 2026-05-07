from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

from ..contracts import Evidence, Task
from ..tools.profile import sample_values, sample_text_columns
from ..tools.schema import SchemaIndex, search_schema
from .evidence_parser import (
    extract_referenced_columns,
    extract_referenced_tables,
    extract_value_mappings,
)

if TYPE_CHECKING:
    from ..llm import LLMClient
    from ..model_registry import ModelRegistry
    from ..schema_types import SchemaGraph

logger = logging.getLogger("nl2sql")


def _find_junction_tables(
    tables: list[str],
    schema_graph: "SchemaGraph",
    all_tables: list[str],
) -> list[str]:
    """Find junction/bridge tables that connect the selected tables.

    A junction table is one that has FKs pointing TO multiple of our selected tables,
    or that sits between two selected tables in the FK graph.
    """
    if not schema_graph or len(tables) < 1:
        return []

    tables_lower = set(t.lower() for t in tables)
    junction_tables = []

    for candidate in all_tables:
        if candidate.lower() in tables_lower:
            continue

        # Check if this table has FKs to multiple of our selected tables
        # OR if it connects two of our tables
        connects_to = set()
        connected_from = set()

        for fk in schema_graph.foreign_keys:
            if fk.from_table.lower() == candidate.lower():
                if fk.to_table.lower() in tables_lower:
                    connects_to.add(fk.to_table.lower())
            if fk.to_table.lower() == candidate.lower():
                if fk.from_table.lower() in tables_lower:
                    connected_from.add(fk.from_table.lower())

        # Junction table: connects to 2+ of our tables, or is connected from our tables
        if len(connects_to) >= 2 or (len(connects_to) >= 1 and len(connected_from) >= 1):
            junction_tables.append(candidate)
            logger.debug("found junction table: %s (connects to: %s)", candidate, connects_to)

    return junction_tables


def _expand_via_fks(
    tables: list[str],
    schema_graph: "SchemaGraph",
    all_tables: list[str],
    max_expand: int = 3,
) -> list[str]:
    """Expand table list by following FK relationships.

    When we have few tables, include directly related tables via FKs.
    """
    if not schema_graph:
        return []

    tables_lower = set(t.lower() for t in tables)
    related = []

    for fk in schema_graph.foreign_keys:
        from_lower = fk.from_table.lower()
        to_lower = fk.to_table.lower()

        # If one side is in our tables, add the other side
        if from_lower in tables_lower and to_lower not in tables_lower:
            # Find original case
            for t in all_tables:
                if t.lower() == to_lower and t not in related:
                    related.append(t)
                    break
        elif to_lower in tables_lower and from_lower not in tables_lower:
            for t in all_tables:
                if t.lower() == from_lower and t not in related:
                    related.append(t)
                    break

    return related[:max_expand]


def _collect_fk_paths(
    tables: list[str],
    schema_graph: "SchemaGraph | None",
) -> list[str]:
    """Collect FK paths among grounded tables for downstream reasoning."""
    if schema_graph is None:
        return []

    grounded = {table.lower(): table for table in tables}
    paths: list[str] = []
    for fk in schema_graph.foreign_keys:
        from_table = grounded.get(fk.from_table.lower())
        to_table = grounded.get(fk.to_table.lower())
        if from_table is None or to_table is None:
            continue
        paths.append(f"{from_table}.{fk.from_column} -> {to_table}.{fk.to_column}")

    return list(dict.fromkeys(paths))


def ground_schema(
    task: Task,
    schema_index: SchemaIndex,
    exclude_tables: list[str] | None = None,
    schema_graph: "SchemaGraph | None" = None,
    llm: Optional["LLMClient"] = None,
    registry: Optional["ModelRegistry"] = None,
) -> Evidence:
    """Ground the schema to find relevant tables for the question.

    Uses hybrid schema linking (LLM + TF-IDF) when available, then
    expands via FK relationships and junction table detection.
    """
    # Try hybrid schema linking first
    linker_tables: list[str] = []
    linker_columns: list[str] = []
    linker_values: list[str] = []
    linker_join_paths: list[str] = []

    # Resolve evidence text once; both the linker and the post-filter use it.
    knowledge: Optional[str] = None
    if task.meta:
        raw = task.meta.get("external_knowledge") or task.meta.get("evidence")
        if isinstance(raw, list):
            knowledge = "\n".join(str(item) for item in raw if item)
        elif raw:
            knowledge = str(raw)

    try:
        from ..schema_linker import link_schema
        # BIRD/Spider2-style datasets carry a per-task hint (``evidence`` /
        # ``external_knowledge``) that often names the authoritative table and
        # column for the question. Surface it to the linker so it can resolve
        # ambiguity when multiple tables share similar columns.
        link_result = link_schema(
            task.question, schema_index,
            schema_graph=schema_graph,
            llm=llm, registry=registry,
            external_knowledge=knowledge,
        )
        linker_tables = link_result.required_tables + link_result.optional_tables
        linker_columns = link_result.required_columns
        linker_values = link_result.value_mentions
        linker_join_paths = link_result.join_paths
        logger.info("schema linker: tables=%s columns=%d values=%d confidence=%.2f",
                    linker_tables, len(linker_columns), len(linker_values), link_result.confidence)
    except Exception as e:
        logger.debug("schema linker failed, using keyword search: %s", e)

    # Hard constraint: if the evidence/external_knowledge text explicitly
    # names schema tables, those tables MUST be in the grounded set. This is
    # a deterministic post-filter that the LLM cannot bypass.
    evidence_tables: list[str] = []
    if knowledge:
        evidence_tables = extract_referenced_tables(
            knowledge, list(schema_index.tables.keys())
        )
        if evidence_tables:
            # Add any evidence-named table the linker missed.
            existing_lower = {t.lower() for t in linker_tables}
            for t in evidence_tables:
                if t.lower() not in existing_lower:
                    linker_tables.insert(0, t)
                    existing_lower.add(t.lower())
                    logger.info(
                        "grounding: enforcing evidence-named table '%s' (linker missed it)",
                        t,
                    )

    # Keyword-based search (always run for recall)
    keyword_tables = search_schema(schema_index, task.question)

    # Filter out excluded tables (from previous failed attempts)
    if exclude_tables:
        keyword_tables = [t for t in keyword_tables if t not in exclude_tables]
        linker_tables = [t for t in linker_tables if t not in exclude_tables]

    # Union both sources (linker first for priority)
    tables = list(dict.fromkeys(linker_tables + keyword_tables))

    # Hard constraint: when evidence names tables, surface them at the front
    # of the grounded list so downstream stages prefer them over noisy
    # keyword matches that may share columns but belong to a different
    # entity. We never *remove* keyword tables here; we only re-order so the
    # evidence-named tables come first.
    if evidence_tables:
        prioritised: list[str] = []
        seen_lower: set[str] = set()
        for t in evidence_tables:
            if t.lower() in seen_lower:
                continue
            prioritised.append(t)
            seen_lower.add(t.lower())
        for t in tables:
            if t.lower() in seen_lower:
                continue
            prioritised.append(t)
            seen_lower.add(t.lower())
        tables = prioritised

    all_tables = list(schema_index.tables.keys())
    if exclude_tables:
        all_tables = [t for t in all_tables if t not in exclude_tables]

    if not tables:
        # Fall back to all tables (minus excluded)
        tables = all_tables[:8]
    else:
        # Expand grounding with junction tables and FK-related tables
        if schema_graph:
            # Find junction tables that connect our selected tables
            junction = _find_junction_tables(tables, schema_graph, all_tables)
            for jt in junction:
                if jt not in tables:
                    tables.append(jt)
                    logger.info("grounding: added junction table '%s'", jt)

            # Expand via FK relationships with multi-hop (up to 2 hops).
            if len(tables) <= 2:
                for hop in range(2):
                    if len(tables) > 4:
                        break
                    related = _expand_via_fks(tables, schema_graph, all_tables)
                    added_any = False
                    for rt in related:
                        if rt not in tables:
                            tables.append(rt)
                            logger.info("grounding: added FK-related table '%s' (hop %d)", rt, hop + 1)
                            added_any = True
                    if not added_any:
                        break

    # Build columns and values
    columns = list(dict.fromkeys(linker_columns))  # Start with linker columns

    # Hard constraint: surface evidence-named columns at the front of the
    # columns list so the spec/generator prompts see them first.
    if knowledge:
        ev_cols_per_table = extract_referenced_columns(
            knowledge,
            {t: schema_index.tables.get(t, []) for t in tables},
        )
        prioritised_cols: list[str] = []
        for table, cols in ev_cols_per_table.items():
            for col in cols:
                ref = f"{table}.{col}"
                if ref not in prioritised_cols:
                    prioritised_cols.append(ref)
                    logger.info(
                        "grounding: prioritising evidence-named column '%s'", ref
                    )
        for ref in columns:
            if ref not in prioritised_cols:
                prioritised_cols.append(ref)
        columns = prioritised_cols

    values = list(linker_values)  # Start with linker value mentions
    column_samples: dict[str, list[str]] = {}

    for table in tables:
        for col in schema_index.tables.get(table, []):
            full_col = f"{table}.{col}"
            if full_col not in columns:
                columns.append(full_col)

        # Sample values from multiple text columns (not just the first one)
        if task.db_path and schema_index.tables.get(table):
            table_cols = schema_index.tables[table]
            # Pick text-like columns for sampling (skip obvious ID columns)
            sample_cols = [c for c in table_cols if not c.lower().endswith("_id") and c.lower() != "id"]
            if not sample_cols:
                sample_cols = table_cols[:1]
            sample_cols = sample_cols[:3]  # Limit to 3 columns per table

            multi_samples: dict[str, list[str]] = {}
            try:
                multi_samples = sample_text_columns(
                    task.db_path, table, sample_cols, k=5, dialect=task.dialect,
                )
            except Exception as exc:
                # sample_text_columns is meant to swallow per-column errors and
                # return partial results; if it raises, treat it as a hard
                # failure for the multi-column path and fall through to the
                # per-column retry below.
                logger.warning(
                    "sample_text_columns raised for table=%s: %s: %s",
                    table,
                    type(exc).__name__,
                    exc,
                )
                multi_samples = {}

            collected_any = False
            for col_name, col_values in multi_samples.items():
                if col_values:
                    values.extend(col_values)
                    column_samples[f"{table}.{col_name}"] = list(col_values)
                    collected_any = True

            if not collected_any:
                # Fallback: try each candidate column independently using the
                # single-column sampler. Only one column has to succeed for
                # the table to retain useful sample annotations.
                logger.warning(
                    "no samples from sample_text_columns for table=%s; "
                    "retrying per-column with sample_values (cols=%s)",
                    table,
                    sample_cols,
                )
                for fallback_col in sample_cols:
                    try:
                        fallback_vals = sample_values(
                            task.db_path,
                            table,
                            fallback_col,
                            k=5,
                            dialect=task.dialect,
                        )
                    except Exception as exc:
                        logger.warning(
                            "sample_values failed for %s.%s: %s: %s",
                            table,
                            fallback_col,
                            type(exc).__name__,
                            exc,
                        )
                        continue
                    if fallback_vals:
                        values.extend(fallback_vals)
                        column_samples[f"{table}.{fallback_col}"] = list(fallback_vals)

    join_paths = list(dict.fromkeys(linker_join_paths + _collect_fk_paths(tables, schema_graph)))

    # Encode evidence-derived value mappings as machine-readable notes so the
    # spec builder and SQL rewriter can enforce literal substitutions.
    notes: list[str] = []
    if knowledge:
        for phrase, hint, value in extract_value_mappings(knowledge):
            notes.append(f"value_mapping: phrase={phrase!r} hint={hint!r} value={value!r}")

    return Evidence(
        tables=tables,
        columns=columns,
        values=values,
        join_paths=join_paths,
        notes=notes,
        column_samples=column_samples,
    )
