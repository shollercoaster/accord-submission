from __future__ import annotations

from typing import List

from .contracts import CTESpec, FilterSpec, JoinSpec, OrderSpec, SelectExpr, Spec


class UnsupportedSQLForSpec(ValueError):
    """Raised when SQL cannot be losslessly converted into the structured accord."""


def parse_sql_to_spec(sql: str, dialect: str = "sqlite") -> Spec:
    try:
        from sqlglot import parse_one
    except ImportError as exc:
        raise RuntimeError("sqlglot is required for SQL-to-accord conversion") from exc

    try:
        statement = parse_one(sql, read=_sqlglot_read_dialect(dialect))
    except Exception as exc:
        raise UnsupportedSQLForSpec(str(exc)) from exc

    return _query_to_spec(statement, dialect=dialect)


def _sqlglot_read_dialect(dialect: str) -> str | None:
    normalized = (dialect or "").lower()
    if normalized in {"postgres", "postgresql"}:
        return "postgres"
    if normalized in {"sqlite", "duckdb", "mysql", "bigquery", "snowflake"}:
        return normalized
    return None


def _query_to_spec(query, *, dialect: str) -> Spec:
    from sqlglot import exp

    if not isinstance(query, exp.Select):
        raise UnsupportedSQLForSpec(f"unsupported query root: {type(query).__name__}")

    with_clause = query.args.get("with_")
    ctes: List[CTESpec] = []
    if with_clause is not None:
        for cte in with_clause.expressions:
            if not isinstance(cte, exp.CTE):
                raise UnsupportedSQLForSpec(f"unsupported CTE node: {type(cte).__name__}")
            if not isinstance(cte.this, exp.Select):
                raise UnsupportedSQLForSpec("only SELECT-backed CTEs can be validated as accords")
            cte_spec = _query_to_spec(cte.this, dialect=dialect)
            ctes.append(
                CTESpec(
                    name=cte.alias_or_name,
                    spec=cte_spec,
                    columns=_output_names(cte_spec),
                    materialized=cte.args.get("materialized"),
                    recursive=bool(with_clause.args.get("recursive")),
                )
            )

    select = [_select_expr(item) for item in query.expressions]
    from_tables = _from_tables(query)
    joins = [_join_spec(join) for join in query.args.get("joins") or []]
    where = _filters(query.args.get("where"))
    group_by = _group_by(query.args.get("group"))
    having = _filters(query.args.get("having"))
    order_clause = query.args.get("order")
    order_by = [_order_spec(item) for item in (order_clause.expressions if order_clause is not None else [])]
    limit = _int_arg(query.args.get("limit"))
    offset = _int_arg(query.args.get("offset"))
    distinct = bool(query.args.get("distinct"))

    return Spec(
        select=select,
        from_tables=from_tables,
        joins=joins,
        where=where,
        group_by=group_by,
        having=having,
        order_by=order_by,
        limit=limit,
        offset=offset,
        distinct=distinct,
        ctes=ctes,
        intent_summary="parsed from direct CTE SQL",
    )


def _output_names(spec: Spec) -> List[str]:
    outputs: List[str] = []
    for expr in spec.select:
        if expr.alias:
            outputs.append(expr.alias)
        elif expr.column == "*":
            outputs.append("*")
        elif "." in expr.column:
            outputs.append(expr.column.rsplit(".", 1)[1])
        else:
            outputs.append(expr.column)
    return outputs


def _select_expr(expression) -> SelectExpr:
    from sqlglot import exp

    alias = expression.alias_or_name or None
    this = expression.this if isinstance(expression, exp.Alias) else expression

    if isinstance(this, exp.Star):
        return SelectExpr(column="*", alias=alias)
    if isinstance(this, exp.Column):
        return SelectExpr(column=this.sql(), alias=alias)
    if isinstance(this, exp.Count):
        distinct = bool(this.args.get("distinct"))
        arg_exprs = this.expressions or ([this.this] if this.this is not None else [])
        if len(arg_exprs) != 1:
            raise UnsupportedSQLForSpec("COUNT with multiple expressions is unsupported")
        target = arg_exprs[0]
        column = "*" if isinstance(target, exp.Star) else _column_sql(target)
        aggregation = "COUNT_DISTINCT" if distinct else "COUNT"
        return SelectExpr(column=column, aggregation=aggregation, alias=alias)
    if isinstance(this, (exp.Sum, exp.Avg, exp.Min, exp.Max)):
        if this.this is None:
            raise UnsupportedSQLForSpec(f"{type(this).__name__.upper()} without argument is unsupported")
        return SelectExpr(
            column=_column_sql(this.this),
            aggregation=type(this).__name__.upper(),
            alias=alias,
        )
    raise UnsupportedSQLForSpec(f"unsupported SELECT expression: {type(this).__name__}")


def _from_tables(query) -> List[str]:
    from sqlglot import exp

    from_clause = query.args.get("from_")
    if from_clause is None:
        return []
    source = from_clause.this
    if isinstance(source, exp.Table):
        return [source.sql()]
    raise UnsupportedSQLForSpec(f"unsupported FROM source: {type(source).__name__}")


def _join_spec(join) -> JoinSpec:
    from sqlglot import exp

    source = join.this
    if not isinstance(source, exp.Table):
        raise UnsupportedSQLForSpec(f"unsupported JOIN source: {type(source).__name__}")
    on_expr = join.args.get("on")
    if on_expr is None or not isinstance(on_expr, exp.EQ):
        raise UnsupportedSQLForSpec("only equality joins are supported in validated accords")
    return JoinSpec(
        table=source.sql(),
        join_type=_join_type(join),
        on_left=_column_sql(on_expr.this),
        on_right=_column_sql(on_expr.expression),
    )


def _join_type(join) -> str:
    side = (join.args.get("side") or "").upper()
    kind = (join.args.get("kind") or "").upper()
    if side in {"LEFT", "RIGHT", "FULL", "CROSS"}:
        return side
    if kind in {"LEFT", "RIGHT", "FULL", "CROSS"}:
        return kind
    return "INNER"


def _filters(clause) -> List[FilterSpec]:
    if clause is None:
        return []
    return [_predicate_to_filter(predicate) for predicate in _flatten_and(clause.this)]


def _flatten_and(expression) -> List:
    from sqlglot import exp

    if isinstance(expression, exp.And):
        return [*_flatten_and(expression.this), *_flatten_and(expression.expression)]
    return [expression]


def _predicate_to_filter(predicate) -> FilterSpec:
    from sqlglot import exp

    if isinstance(predicate, exp.Paren):
        return _predicate_to_filter(predicate.this)
    if isinstance(predicate, exp.Between):
        return FilterSpec(
            column=_column_sql(predicate.this),
            op="BETWEEN",
            value=f"{_value_sql(predicate.args.get('low'))} AND {_value_sql(predicate.args.get('high'))}",
            value_type="literal",
        )
    if isinstance(predicate, exp.In):
        target = predicate.this
        query = predicate.args.get("query")
        values = predicate.args.get("expressions") or []
        if query is not None:
            return FilterSpec(
                column=_column_sql(target),
                op="IN",
                value=query.sql(),
                value_type="subquery",
            )
        return FilterSpec(
            column=_column_sql(target),
            op="IN",
            value=", ".join(_value_sql(value) for value in values),
            value_type="literal",
        )
    if isinstance(predicate, exp.Like):
        return FilterSpec(
            column=_column_sql(predicate.this),
            op="LIKE",
            value=_literal_value(predicate.expression),
            value_type="literal",
        )
    if isinstance(predicate, exp.Is):
        rhs = predicate.expression
        if isinstance(rhs, exp.Null):
            return FilterSpec(column=_column_sql(predicate.this), op="IS NULL", value="", value_type="literal")
        raise UnsupportedSQLForSpec(f"unsupported IS predicate: {predicate.sql()}")
    if isinstance(predicate, exp.Not):
        inner = predicate.this
        if isinstance(inner, exp.Is) and isinstance(inner.expression, exp.Null):
            return FilterSpec(column=_column_sql(inner.this), op="IS NOT NULL", value="", value_type="literal")
        raise UnsupportedSQLForSpec(f"unsupported NOT predicate: {predicate.sql()}")
    if isinstance(predicate, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)):
        return FilterSpec(
            column=_column_sql(predicate.this),
            op=_binary_operator(predicate),
            value=_value_sql(predicate.expression),
            value_type=_value_type(predicate.expression),
        )
    raise UnsupportedSQLForSpec(f"unsupported predicate: {type(predicate).__name__}")


def _binary_operator(predicate) -> str:
    from sqlglot import exp

    mapping = {
        exp.EQ: "=",
        exp.NEQ: "!=",
        exp.GT: ">",
        exp.GTE: ">=",
        exp.LT: "<",
        exp.LTE: "<=",
    }
    for klass, operator in mapping.items():
        if isinstance(predicate, klass):
            return operator
    raise UnsupportedSQLForSpec(f"unsupported binary operator: {type(predicate).__name__}")


def _group_by(group_clause) -> List[str]:
    if group_clause is None:
        return []
    return [_column_sql(expression) for expression in group_clause.expressions or []]


def _order_spec(expression) -> OrderSpec:
    return OrderSpec(
        column=_column_sql(expression.this),
        direction="DESC" if bool(expression.args.get("desc")) else "ASC",
    )


def _column_sql(expression) -> str:
    from sqlglot import exp

    if isinstance(expression, exp.Column):
        return expression.sql()
    raise UnsupportedSQLForSpec(f"unsupported column expression: {type(expression).__name__}")


def _value_sql(expression) -> str:
    from sqlglot import exp

    if isinstance(expression, exp.Literal):
        return _literal_value(expression)
    if isinstance(expression, exp.Column):
        return expression.sql()
    if isinstance(expression, exp.Subquery):
        return expression.sql()
    if isinstance(expression, exp.Tuple):
        return ", ".join(_value_sql(item) for item in expression.expressions)
    raise UnsupportedSQLForSpec(f"unsupported value expression: {type(expression).__name__}")


def _value_type(expression) -> str:
    from sqlglot import exp

    if isinstance(expression, exp.Column):
        return "column"
    if isinstance(expression, exp.Subquery):
        return "subquery"
    return "literal"


def _literal_value(literal) -> str:
    from sqlglot import exp

    if not isinstance(literal, exp.Literal):
        raise UnsupportedSQLForSpec(f"unsupported literal expression: {type(literal).__name__}")
    return str(literal.this)


def _int_arg(node) -> int | None:
    if node is None:
        return None
    expression = node.args.get("expression")
    if expression is None:
        return None
    try:
        return int(str(expression.this))
    except (TypeError, ValueError, AttributeError) as exc:
        raise UnsupportedSQLForSpec(f"unsupported integer clause: {node}") from exc
