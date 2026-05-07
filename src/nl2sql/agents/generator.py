from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from ..config import Config
from ..contracts import Candidate, Evidence, Plan, Spec, SelectExpr, FilterSpec, JoinSpec, OrderSpec, CTESpec
from ..llm import LLMClient
from ..tools.normalize import (
    detect_compact_date_columns,
    normalize_sql,
    rewrite_compact_date_predicates,
)

if TYPE_CHECKING:
    from ..model_registry import ModelRegistry


_STYLES = [
    "direct",
    "cte",
    "explicit_joins",
    "verbose_aliases",
]

_DISPLAY_NAME_COLUMNS = (
    "name",
    "title",
    "label",
    "description",
)


def _swap_id_selects_to_display_columns(spec: Spec, evidence: Evidence) -> Optional[Spec]:
    """Swap selected ID columns for display columns when grounded schema offers both."""
    available_columns: dict[str, dict[str, str]] = {}
    for column_ref in evidence.columns:
        if "." not in column_ref:
            continue
        table_name, column_name = column_ref.split(".", 1)
        table_columns = available_columns.setdefault(table_name, {})
        table_columns[column_name.lower()] = column_name

    changed = False
    rewritten: List[SelectExpr] = []
    for expr in spec.select:
        if expr.aggregation or expr.column == "*" or "." not in expr.column:
            rewritten.append(expr)
            continue

        table_name, column_name = expr.column.split(".", 1)
        column_lower = column_name.lower()
        if column_lower != "id" and not column_lower.endswith("_id"):
            rewritten.append(expr)
            continue

        table_columns = available_columns.get(table_name, {})
        display_column = next(
            (table_columns[name] for name in _DISPLAY_NAME_COLUMNS if name in table_columns),
            None,
        )
        if display_column is None:
            rewritten.append(expr)
            continue

        rewritten.append(
            SelectExpr(
                column=f"{table_name}.{display_column}",
                aggregation=expr.aggregation,
                alias=expr.alias,
                distinct=expr.distinct,
            )
        )
        changed = True

    if not changed:
        return None

    return Spec(
        select=rewritten,
        from_tables=spec.from_tables,
        joins=spec.joins,
        where=spec.where,
        group_by=spec.group_by,
        having=spec.having,
        order_by=spec.order_by,
        limit=spec.limit,
        offset=spec.offset,
        distinct=spec.distinct,
        ctes=spec.ctes,
        pivot=spec.pivot,
        grain_entities=spec.grain_entities,
        time_column=spec.time_column,
        time_granularity=spec.time_granularity,
        assumptions=spec.assumptions,
        ambiguities=spec.ambiguities,
        intent_summary=spec.intent_summary,
    )


def _generate_diversity_specs(spec: Spec, evidence: Evidence) -> List[Tuple[Spec, str]]:
    """Generate variant specs for candidate diversity.
    
    Returns list of (Spec, variant_name) tuples.
    """
    variants = []
    
    # Variant 1: Force DISTINCT if not already set
    if not spec.distinct and not any(s.aggregation for s in spec.select):
        distinct_spec = Spec(
            select=spec.select,
            from_tables=spec.from_tables,
            joins=spec.joins,
            where=spec.where,
            group_by=spec.group_by,
            having=spec.having,
            order_by=spec.order_by,
            limit=spec.limit,
            offset=spec.offset,
            distinct=True,
            ctes=spec.ctes,
            pivot=spec.pivot,
            grain_entities=spec.grain_entities,
            time_column=spec.time_column,
            time_granularity=spec.time_granularity,
            assumptions=spec.assumptions,
            ambiguities=spec.ambiguities,
            intent_summary=spec.intent_summary,
        )
        variants.append((distinct_spec, "distinct"))

    display_name_spec = _swap_id_selects_to_display_columns(spec, evidence)
    if display_name_spec is not None:
        variants.append((display_name_spec, "display_name"))

    return variants


def _render_select_expr(expr: SelectExpr) -> str:
    """Render a SelectExpr to SQL fragment."""
    col = expr.column
    if expr.aggregation:
        if expr.aggregation == "COUNT_DISTINCT":
            result = f"COUNT(DISTINCT {col})"
        else:
            result = f"{expr.aggregation}({col})"
    else:
        result = col
    if expr.alias:
        result = f"{result} AS {expr.alias}"
    return result


def _render_filter(f: FilterSpec) -> str:
    """Render a FilterSpec to SQL WHERE clause fragment."""
    if f.op.upper() in ("IS NULL", "IS NOT NULL"):
        return f"{f.column} {f.op}"
    
    value = f.value
    
    # Handle array/list values like ['2014', '2015'] -> IN ('2014', '2015')
    if value.startswith('[') and value.endswith(']'):
        try:
            import json
            items = json.loads(value)
            if isinstance(items, list) and items:
                quoted_items = ", ".join(f"'{item}'" if not str(item).replace(".", "").replace("-", "").isdigit() else str(item) for item in items)
                return f"{f.column} IN ({quoted_items})"
        except (json.JSONDecodeError, TypeError):
            pass
    
    if f.value_type == "literal":
        # Quote string values
        if value.replace(".", "").replace("-", "").isdigit():
            return f"{f.column} {f.op} {value}"
        elif value.startswith("(") and value.endswith(")"):
            # IN clause
            return f"{f.column} {f.op} {value}"
        else:
            return f"{f.column} {f.op} '{value}'"
    else:
        return f"{f.column} {f.op} {value}"


def _render_join(j: JoinSpec) -> str:
    """Render a JoinSpec to SQL JOIN clause."""
    return f"{j.join_type} JOIN {j.table} ON {j.on_left} = {j.on_right}"


def _render_order(o: OrderSpec) -> str:
    """Render an OrderSpec to SQL ORDER BY fragment."""
    result = f"{o.column} {o.direction}"
    if o.nulls:
        result += f" NULLS {o.nulls}"
    return result


def _render_cte(cte: CTESpec, dialect: str = "sqlite") -> str:
    """Render a CTE definition."""
    if cte.raw_sql:
        body = cte.raw_sql.strip().rstrip(";")
    elif cte.spec is not None:
        body = _spec_to_sql(cte.spec, dialect=dialect)
    else:
        body = "SELECT 1"

    column_list = f"({', '.join(cte.columns)})" if cte.columns else ""
    materialized_hint = ""
    if cte.materialized is not None and dialect.lower() in ("postgres", "postgresql"):
        materialized_hint = " MATERIALIZED" if cte.materialized else " NOT MATERIALIZED"

    if cte.columns:
        return f"{cte.name}{column_list} AS{materialized_hint} ({body})"
    return f"{cte.name}{column_list} AS{materialized_hint} ({body})"


def _safe_pivot_alias(value: str, index: int) -> str:
    alias = re.sub(r"\W+", "_", value).strip("_")
    return alias or f"pivot_{index + 1}"


def _render_pivot_exprs(spec: Spec) -> List[str]:
    if spec.pivot is None or not spec.pivot.pivot_values:
        return []

    pivot_exprs: List[str] = []
    for idx, pivot_value in enumerate(spec.pivot.pivot_values):
        alias = _safe_pivot_alias(pivot_value, idx)
        pivot_exprs.append(
            f"{spec.pivot.agg_function}(CASE WHEN {spec.pivot.pivot_column} = '{pivot_value}' "
            f"THEN {spec.pivot.value_column} END) AS {alias}"
        )
    return pivot_exprs


def _spec_to_sql(spec: Spec, style: str = "direct", dialect: str = "sqlite") -> str:
    """Convert a Spec directly to SQL."""
    parts = []

    if spec.ctes:
        with_keyword = "WITH RECURSIVE" if any(cte.recursive for cte in spec.ctes) else "WITH"
        parts.append(f"{with_keyword} {', '.join(_render_cte(cte, dialect) for cte in spec.ctes)}")

    # SELECT clause
    if not spec.select:
        select_str = "*"
    else:
        select_exprs = [_render_select_expr(e) for e in spec.select]
        select_exprs.extend(_render_pivot_exprs(spec))
        select_str = ", ".join(select_exprs)

    if spec.distinct and not any(e.aggregation for e in spec.select):
        parts.append(f"SELECT DISTINCT {select_str}")
    else:
        parts.append(f"SELECT {select_str}")

    # FROM clause
    if spec.from_tables:
        parts.append(f"FROM {', '.join(spec.from_tables)}")

    # JOINs
    for join in spec.joins:
        parts.append(_render_join(join))

    # WHERE clause
    if spec.where:
        where_parts = [_render_filter(f) for f in spec.where]
        parts.append(f"WHERE {' AND '.join(where_parts)}")

    # GROUP BY
    if spec.group_by:
        parts.append(f"GROUP BY {', '.join(spec.group_by)}")

    # HAVING
    if spec.having:
        having_parts = [_render_filter(f) for f in spec.having]
        parts.append(f"HAVING {' AND '.join(having_parts)}")

    # ORDER BY
    if spec.order_by:
        order_parts = [_render_order(o) for o in spec.order_by]
        parts.append(f"ORDER BY {', '.join(order_parts)}")

    # LIMIT
    if spec.limit is not None:
        parts.append(f"LIMIT {spec.limit}")
    if spec.offset is not None and spec.limit is not None:
        parts.append(f"OFFSET {spec.offset}")

    return " ".join(parts)


def _next_candidate_id(candidates: List[Candidate]) -> str:
    """Allocate a candidate ID that is unique within the current batch."""
    return f"c{len(candidates) + 1}"


def _heuristic_candidate(evidence: Evidence, candidate_id: str, limit: Optional[int]) -> Candidate:
    table = evidence.tables[0] if evidence.tables else ""
    sql = f"SELECT * FROM {table}" if table else "SELECT 1"
    if limit:
        sql += f" LIMIT {limit}"
    return Candidate(candidate_id=candidate_id, sql=sql)


def _build_prompt(
    spec: Spec,
    evidence: Evidence,
    style: str,
    dialect: str = "",
    few_shot_text: str = "",
) -> str:
    """Build the generation prompt from the Spec."""
    # Render spec details for the prompt
    select_desc = []
    for s in spec.select:
        if s.aggregation:
            select_desc.append(f"{s.aggregation}({s.column})" + (f" AS {s.alias}" if s.alias else ""))
        else:
            select_desc.append(s.column + (f" AS {s.alias}" if s.alias else ""))

    where_desc = [f"{f.column} {f.op} {f.value}" for f in spec.where]
    order_desc = [f"{o.column} {o.direction}" for o in spec.order_by]
    join_desc = [f"{j.join_type} JOIN {j.table}" for j in spec.joins]

    prompt = (
        "You are SQLGen. Generate a SQL query based on the specification below.\n"
        "Return JSON with a single key 'sql' containing the SQL query.\n\n"
    )

    if dialect:
        from ..dialect_guidance import get_dialect_guidance
        prompt += get_dialect_guidance(dialect) + "\n\n"

    if few_shot_text:
        prompt += few_shot_text + "\n"

    if spec.ctes:
        prompt += "CTEs:\n"
        for cte in spec.ctes:
            prompt += f"  {cte.name}:\n"
            if cte.columns:
                prompt += f"    Columns: {', '.join(cte.columns)}\n"
            if cte.raw_sql:
                prompt += f"    SQL: {cte.raw_sql}\n"
            elif cte.spec is not None:
                prompt += f"    SQL: {_spec_to_sql(cte.spec, dialect=dialect)}\n"
        prompt += "\n"

    prompt += (
        f"Intent: {spec.intent_summary}\n"
        f"Style: {style}\n\n"
        "Query Specification:\n"
        f"  SELECT: {', '.join(select_desc) if select_desc else '*'}\n"
        f"  FROM: {', '.join(spec.from_tables)}\n"
    )

    if join_desc:
        prompt += f"  JOINS: {'; '.join(join_desc)}\n"
    if where_desc:
        prompt += f"  WHERE: {' AND '.join(where_desc)}\n"
    if spec.group_by:
        prompt += f"  GROUP BY: {', '.join(spec.group_by)}\n"
    if order_desc:
        prompt += f"  ORDER BY: {', '.join(order_desc)}\n"
    if spec.limit is not None:
        prompt += f"  LIMIT: {spec.limit}\n"
    if spec.offset is not None:
        prompt += f"  OFFSET: {spec.offset}\n"
    if spec.distinct:
        prompt += "  DISTINCT: true\n"
    if spec.assumptions:
        prompt += f"  Assumptions: {'; '.join(spec.assumptions)}\n"

    prompt += f"\nAvailable tables: {', '.join(evidence.tables)}\n"
    prompt += f"Available columns: {', '.join(evidence.columns[:40])}\n"

    return prompt


def generate_candidates(
    spec: Spec,
    plan: Plan,
    evidence: Evidence,
    cfg: Config,
    llm: Optional[LLMClient] = None,
    dialect: str = "sqlite",
    question: str = "",
    registry: Optional["ModelRegistry"] = None,
    few_shot_text: str = "",
) -> List[Candidate]:
    cfg.validate()
    logger = logging.getLogger("nl2sql")
    candidates: List[Candidate] = []

    # Resolve provider for SQL generation
    complete_json = None
    if registry is not None:
        from ..model_registry import ModelRole
        provider = registry.get_with_fallback(ModelRole.SQL_GENERATOR)
        complete_json = provider.complete_json
    elif llm is not None:
        complete_json = llm.complete_json
    
    if complete_json is None:
        # No LLM - try to generate SQL directly from spec
        try:
            sql = _spec_to_sql(spec, dialect=dialect)
            sql = normalize_sql(sql, dialect=dialect)
            if sql:
                candidates.append(Candidate(candidate_id=_next_candidate_id(candidates), sql=sql))
                return candidates
        except Exception:
            pass
        candidates.append(_heuristic_candidate(evidence, _next_candidate_id(candidates), spec.limit))
        return candidates
    
    last_error: Optional[Exception] = None
    prompts: List[Tuple[int, str]] = []
    
    # Check for pre-built SQL from specialized agents (set-ops, etc.)
    from .set_ops import extract_set_ops_sql
    set_ops_sql = extract_set_ops_sql(spec)
    if set_ops_sql:
        set_ops_sql = normalize_sql(set_ops_sql, dialect=dialect)
        if set_ops_sql:
            candidates.append(Candidate(candidate_id=_next_candidate_id(candidates), sql=set_ops_sql, plan="set-ops-agent"))
            logger.info("using pre-built SQL from set-ops agent")
            return candidates  # Set-ops SQL is authoritative, no need for variations
    
    # First candidate: direct spec-to-SQL rendering (no LLM)
    try:
        direct_sql = _spec_to_sql(spec, dialect=dialect)
        direct_sql = normalize_sql(direct_sql, dialect=dialect)
        if direct_sql:
            candidates.append(Candidate(candidate_id=_next_candidate_id(candidates), sql=direct_sql, plan="spec-to-sql"))
    except Exception as exc:
        logger.debug("spec-to-sql failed: %s", exc)
    
    # Diversity candidates: variations on the spec
    diversity_specs = _generate_diversity_specs(spec, evidence)
    for i, (variant_spec, variant_name) in enumerate(diversity_specs):
        try:
            variant_sql = _spec_to_sql(variant_spec, dialect=dialect)
            variant_sql = normalize_sql(variant_sql, dialect=dialect)
            if variant_sql and variant_sql not in [c.sql for c in candidates]:
                candidates.append(Candidate(
                    candidate_id=_next_candidate_id(candidates),
                    sql=variant_sql,
                    plan=f"spec-to-sql-{variant_name}"
                ))
        except Exception as exc:
            logger.debug("diversity candidate %s failed: %s", variant_name, exc)
    
    # Remaining candidates: LLM-generated variations
    for i in range(1, cfg.max_candidates):
        style = _STYLES[i % len(_STYLES)]
        prompt = _build_prompt(spec, evidence, style, dialect=dialect, few_shot_text=few_shot_text)
        prompts.append((i, prompt))
    
    parallelism = min(cfg.candidate_parallelism, len(prompts))
    if parallelism <= 1:
        for i, prompt in prompts:
            try:
                payload = complete_json(prompt)
            except Exception as exc:
                last_error = exc
                logger.warning("candidate generation failed: %s", exc)
                continue
            sql = normalize_sql(str(payload.get("sql", "")), dialect=dialect)
            if not sql:
                logger.debug("candidate=%d empty sql", i + 1)
                continue
            candidates.append(Candidate(candidate_id=_next_candidate_id(candidates), sql=sql, plan="; ".join(plan.steps)))
    else:
        results: Dict[int, Dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=parallelism) as executor:
            future_map = {executor.submit(complete_json, prompt): idx for idx, prompt in prompts}
            for future in as_completed(future_map):
                idx = future_map[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    last_error = exc
                    logger.warning("candidate generation failed: %s", exc)
        for i, _prompt in prompts:
            payload_data = results.get(i)
            if payload_data is None:
                continue
            sql = normalize_sql(str(payload_data.get("sql", "")), dialect=dialect)
            if not sql:
                logger.debug("candidate=%d empty sql", i + 1)
                continue
            candidates.append(Candidate(candidate_id=_next_candidate_id(candidates), sql=sql, plan="; ".join(plan.steps)))
    
    if not candidates:
        if last_error is not None:
            raise RuntimeError(f"no candidates produced: {last_error}") from last_error
        raise RuntimeError("no candidates produced: empty sql")

    # Apply SQL-level post-processing fixes
    candidates = _apply_sql_fixes(
        candidates,
        spec,
        question,
        dialect,
        column_samples=evidence.column_samples,
        evidence_notes=list(evidence.notes),
    )

    return candidates


def _apply_sql_fixes(
    candidates: List[Candidate],
    spec: Spec,
    question: str,
    dialect: str,
    column_samples: Optional[Dict[str, List[str]]] = None,
    evidence_notes: Optional[List[str]] = None,
) -> List[Candidate]:
    """Apply post-processing fixes to generated SQL strings.

    Catches cases where spec-level fixes didn't propagate to LLM candidates.
    """
    import re
    fix_logger = logging.getLogger("nl2sql")
    question_lower = question.lower()
    asked_for_distinct = any(word in question_lower for word in ("distinct", "unique", "different"))

    # Identify columns that store compact-date strings (YYYY/YYYYMM/YYYYMMDD)
    # so we can rewrite ISO/strftime predicates the LLM may have emitted.
    compact_date_columns = detect_compact_date_columns(column_samples)
    yyyymm_targets = compact_date_columns

    # Parse evidence-derived value mappings once. These hold deterministic
    # ``(natural_phrase, column_or_table_hint, literal_value)`` triples that
    # let us rewrite literals in WHERE clauses when the column matches.
    from .evidence_parser import parse_value_mapping_notes
    value_mappings = parse_value_mapping_notes(evidence_notes or [])

    fixed_candidates = []
    for c in candidates:
        sql = c.sql

        # Fix 0: rewrite ISO/strftime predicates against compact-date columns.
        # Done before other fixes so downstream regexes see the rewritten form.
        if yyyymm_targets and sql:
            rewritten = rewrite_compact_date_predicates(sql, yyyymm_targets)
            if rewritten != sql:
                fix_logger.debug(
                    "compact-date rewrite applied (cols=%s)",
                    ",".join(sorted(yyyymm_targets)),
                )
                sql = rewritten

        # Fix 0b: enforce evidence value mappings on WHERE-clause literals.
        # Each mapping is (phrase, hint, value). When the SQL contains a
        # predicate ``<column> = '<phrase>'`` AND ``<column>`` matches the
        # hint (qualified ``table.column`` or bare ``column``), rewrite the
        # literal to the canonical ``value``. Conservative by design — we
        # require an explicit column match to avoid spurious substitutions.
        if value_mappings and sql:
            for phrase, hint, value in value_mappings:
                if not phrase or not value or not hint:
                    continue
                # Build a column matcher from the hint. The hint can be
                # ``table.column``, plain ``column``, or just a table name; in
                # the last case we cannot anchor the rewrite to a column and
                # therefore skip it.
                hint_parts = hint.split(".")
                if len(hint_parts) == 2:
                    hint_table, hint_column = hint_parts
                    col_pattern = (
                        rf"(?:{re.escape(hint_table)}\s*\.\s*)?"
                        rf"{re.escape(hint_column)}"
                    )
                elif len(hint_parts) == 1:
                    # Plain identifier — could be a column OR a table. We
                    # only rewrite when it appears as a column (i.e., on the
                    # left side of ``=``) so a stray table-name match cannot
                    # corrupt unrelated literals.
                    col_pattern = (
                        rf"(?:[A-Za-z_][A-Za-z0-9_]*\s*\.\s*)?"
                        rf"{re.escape(hint_parts[0])}"
                    )
                else:
                    continue

                # Match: <col> [= | LIKE] '<phrase>' (case-insensitive on phrase)
                rewrite_pattern = re.compile(
                    rf"(?P<col>{col_pattern})"
                    rf"(?P<op>\s*(?:=|LIKE)\s*)"
                    rf"'(?P<lit>{re.escape(phrase)})'",
                    flags=re.IGNORECASE,
                )

                def _do_replace(match: "re.Match[str]") -> str:
                    return f"{match.group('col')}{match.group('op')}'{value}'"

                new_sql, n = rewrite_pattern.subn(_do_replace, sql)
                if n > 0:
                    fix_logger.info(
                        "evidence value-mapping rewrite: '%s' -> '%s' on %s (%d sites)",
                        phrase, value, hint, n,
                    )
                    sql = new_sql
        
        # Fix 1: AVG(...) -> Average only when spec already targets an Average column.
        has_average_column = any(
            s.column.split(".")[-1].lower() == "average" for s in spec.select if s.column
        )
        if has_average_column and (
            re.search(r'\bthe\s+average\b', question_lower)
            or re.search(r'\band\s+average\b', question_lower)
        ):
            # Replace AVG(anything) AS *average* with just Average (preserving alias if present).
            sql = re.sub(r'\bAVG\s*\(\s*\w+(?:\.\w+)?\s*\)\s+(AS\s+\w*average\w*)', r'Average \1', sql, flags=re.IGNORECASE)
            # Replace AVG(Average) with just Average.
            sql = re.sub(r'\bAVG\s*\(\s*(\w+\.)?Average\s*\)', r'\1Average', sql, flags=re.IGNORECASE)
            # If still has AVG without alias in a MAX/AVG context, replace it.
            if 'AVG(' in sql.upper() and 'MAX(' in sql.upper():
                sql = re.sub(r',\s*AVG\s*\(\s*\w+(?:\.\w+)?\s*\)', ', Average', sql, flags=re.IGNORECASE)
        
        # Fix 2: Remove alias from replaced aggregation.
        if has_average_column:
            sql = re.sub(r'(\w+\.Average)\s+AS\s+\w+', r'\1', sql, flags=re.IGNORECASE)
            sql = re.sub(r'\bAverage\s+AS\s+\w+', 'Average', sql, flags=re.IGNORECASE)
        
        # Fix 3: Superlative cleanup and MIN subquery normalization.
        superlative_words = ['most', 'highest', 'largest', 'greatest', 'maximum',
                             'least', 'fewest', 'lowest', 'smallest', 'minimum', 'youngest', 'oldest']
        if any(w in question_lower for w in superlative_words):
            if 'LIMIT 1' in sql.upper():
                # Remove COUNT(*) AS alias from SELECT, keep it only for ORDER BY.
                sql = re.sub(r',\s*COUNT\s*\(\s*\*\s*\)\s+AS\s+\w+', '', sql, flags=re.IGNORECASE)
                sql = re.sub(r'COUNT\s*\(\s*\*\s*\)\s+AS\s+\w+\s*,\s*', '', sql, flags=re.IGNORECASE)

            # Prefer ORDER BY over MIN subquery for deterministic top-1.
            min_match = re.search(
                r'WHERE\s+(?P<expr>[^=]+?)\s*=\s*\(SELECT\s+MIN\([\s\S]+?\)\s+FROM\s+\w+(?:\s+AS\s+\w+)?\s*\)',
                sql,
                flags=re.IGNORECASE,
            )
            if min_match:
                order_expr = min_match.group('expr').strip()
                sql = re.sub(r'\s*WHERE\s+[^\n]+\(SELECT\s+MIN\([\s\S]+?\)\s+FROM\s+\w+(?:\s+AS\s+\w+)?\s*\)\s*', ' ', sql, flags=re.IGNORECASE)
                if 'ORDER BY' not in sql.upper():
                    if 'LIMIT 1' in sql.upper():
                        sql = re.sub(r'\s*LIMIT\s+1', f' ORDER BY {order_expr} ASC LIMIT 1', sql, flags=re.IGNORECASE)
                    else:
                        sql = re.sub(r'\s*;?\s*$', f' ORDER BY {order_expr} ASC LIMIT 1', sql)

            cte_min_match = re.search(
                r'WHERE\s+(?P<expr>[^=]+?)\s*=\s*\(SELECT\s+\w+\s+FROM\s+\w+(?:\s+AS\s+\w+)?\s*\)',
                sql,
                flags=re.IGNORECASE,
            )
            if cte_min_match and re.search(r'\bMIN\s*\(', sql, flags=re.IGNORECASE):
                order_expr = cte_min_match.group('expr').strip()
                sql = re.sub(r'\s*WHERE\s+[^\n]+\(SELECT\s+\w+\s+FROM\s+\w+\s*\)\s*', ' ', sql, flags=re.IGNORECASE)
                if 'ORDER BY' not in sql.upper():
                    if 'LIMIT 1' in sql.upper():
                        sql = re.sub(r'\s*LIMIT\s+1', f' ORDER BY {order_expr} ASC LIMIT 1', sql, flags=re.IGNORECASE)
                    else:
                        sql = re.sub(r'\s*;?\s*$', f' ORDER BY {order_expr} ASC LIMIT 1', sql)

        # Fix 4: Remove SELECT DISTINCT only when not requested and main query has no JOINs.
        if not asked_for_distinct:
            stripped_sql = sql.lstrip()
            if stripped_sql.upper().startswith('SELECT DISTINCT'):
                main_sql = stripped_sql
                stop_tokens = [' WHERE ', ' GROUP BY ', ' ORDER BY ', ' LIMIT ', ';']
                cut = len(main_sql)
                for token in stop_tokens:
                    idx = main_sql.upper().find(token)
                    if idx != -1:
                        cut = min(cut, idx)
                main_head = main_sql[:cut]
                if ' JOIN ' not in main_head.upper():
                    sql = re.sub(r'\bSELECT\s+DISTINCT\b', 'SELECT', sql, flags=re.IGNORECASE)
        
        if sql != c.sql:
            fix_logger.debug("SQL fix applied: %s → %s", c.sql[:50], sql[:50])
            sql = normalize_sql(sql, dialect=dialect)
        
        fixed_candidates.append(Candidate(
            candidate_id=c.candidate_id,
            sql=sql,
            plan=c.plan,
        ))
    
    return fixed_candidates
