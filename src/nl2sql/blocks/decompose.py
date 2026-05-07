"""Decompose Spec to BlockSequence.

This module converts the untyped Spec (LLM output) into a typed BlockSequence
that can be validated and rendered to SQL.

The conversion is straightforward:
- from_tables -> FromBlock, JoinBlocks
- where -> FilterBlocks
- group_by -> GroupBlock
- select with aggregations -> AggregateBlock + SelectBlock
- having -> HavingBlock
- order_by -> OrderBlock
- limit -> LimitBlock
- distinct -> DistinctBlock
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

from .base import Block
from .core import (
    FromBlock,
    FromCTEBlock,
    JoinBlock,
    FilterBlock,
    GroupBlock,
    AggregateBlock,
    SelectBlock,
    OrderBlock,
    LimitBlock,
    DistinctBlock,
    HavingBlock,
)
from .sequence import BlockSequence, CTEBlock

if TYPE_CHECKING:
    from ..contracts import Spec, CTESpec
    from ..schema_types import SchemaGraph


def decompose_to_blocks(spec: "Spec", schema: "SchemaGraph") -> BlockSequence:
    """Convert a Spec to a BlockSequence.
    
    Args:
        spec: The untyped query specification
        schema: Database schema for validation
        
    Returns:
        BlockSequence ready for type checking
    """
    seq = BlockSequence(schema=schema)
    
    # First, handle CTEs
    seen_ctes: set[str] = set()
    for cte_spec in spec.ctes:
        cte_block = _decompose_cte(cte_spec, schema, seen_ctes)
        seq.add_cte(cte_block)
        seen_ctes.add(cte_spec.name)
    
    # Build main query blocks
    blocks = _spec_to_blocks(spec, schema, seen_ctes)
    for block in blocks:
        seq.add(block)
    
    return seq


def _decompose_cte(cte_spec: "CTESpec", schema: "SchemaGraph", available_ctes: set[str]) -> CTEBlock:
    """Convert a CTESpec to a CTEBlock."""
    if cte_spec.spec:
        blocks = _spec_to_blocks(cte_spec.spec, schema, available_ctes)
    else:
        # Raw SQL CTE - can't type check
        blocks = []
    
    return CTEBlock(
        name=cte_spec.name,
        blocks=blocks,
    )


def _spec_to_blocks(spec: "Spec", schema: "SchemaGraph", available_ctes: set[str] | None = None) -> List[Block]:
    """Convert Spec fields to ordered list of blocks."""
    available_ctes = {name.lower() for name in (available_ctes or set())}
    blocks: List[Block] = []
    
    # 1. FROM clause
    if spec.from_tables:
        # First table is primary FROM
        first_table = spec.from_tables[0]
        if first_table.lower() in available_ctes:
            blocks.append(FromCTEBlock(cte_name=first_table))
        else:
            blocks.append(FromBlock(table=first_table))
        
        # Additional tables without explicit joins become implicit joins
        # (usually CROSS JOIN or need ON clause)
        for i, table in enumerate(spec.from_tables[1:], 1):
            # Check if there's an explicit join for this table
            has_explicit_join = any(
                j.table.lower() == table.lower() 
                for j in spec.joins
            )
            if not has_explicit_join:
                # Implicit join (comma-separated in FROM)
                blocks.append(JoinBlock(
                    table=table,
                    join_type="CROSS",  # Or could try to infer from schema
                    source_is_cte=table.lower() in available_ctes,
                ))
    
    # 2. Explicit JOINs
    for join in spec.joins:
        blocks.append(JoinBlock(
            table=join.table,
            join_type=join.join_type,
            on_left=join.on_left,
            on_right=join.on_right,
            source_is_cte=join.table.lower() in available_ctes,
        ))
    
    # 3. WHERE filters
    for filt in spec.where:
        blocks.append(FilterBlock(
            column=filt.column,
            op=filt.op,
            value=filt.value,
            value_type=filt.value_type,
        ))
    
    # 4. GROUP BY
    if spec.group_by:
        blocks.append(GroupBlock(columns=list(spec.group_by)))
    
    # 5. Aggregations (extracted from SELECT)
    aggregations = []
    for sel in spec.select:
        if sel.aggregation:
            aggregations.append((
                sel.aggregation,
                sel.column,
                sel.alias or f"{sel.aggregation.lower()}_{sel.column.replace('.', '_').replace('*', 'all')}",
            ))
    
    if aggregations:
        blocks.append(AggregateBlock(aggregations=aggregations))
    
    # 6. HAVING
    for hav in spec.having:
        blocks.append(HavingBlock(
            column=hav.column,
            op=hav.op,
            value=hav.value,
        ))
    
    # 7. SELECT projection
    # Build column list and aliases
    select_columns = []
    select_aliases = []
    
    for sel in spec.select:
        if sel.aggregation:
            # Aggregated column - reference by alias
            agg_name = sel.alias or f"{sel.aggregation.lower()}_{sel.column.replace('.', '_').replace('*', 'all')}"
            select_columns.append(agg_name)
            select_aliases.append(sel.alias if sel.alias != agg_name else None)
        else:
            select_columns.append(sel.column)
            select_aliases.append(sel.alias)
    
    if select_columns:
        blocks.append(SelectBlock(
            columns=select_columns,
            aliases=select_aliases,
        ))
    
    # 8. DISTINCT (applies to SELECT)
    if spec.distinct:
        blocks.append(DistinctBlock())
    
    # 9. ORDER BY
    if spec.order_by:
        blocks.append(OrderBlock(
            columns=[o.column for o in spec.order_by],
            directions=[o.direction for o in spec.order_by],
            nulls=[o.nulls for o in spec.order_by],
        ))
    
    # 10. LIMIT
    if spec.limit is not None:
        blocks.append(LimitBlock(limit=spec.limit, offset=spec.offset))
    
    return blocks


def blocks_to_spec(blocks: List[Block]) -> "Spec":
    """Convert BlockSequence back to Spec (inverse of decompose).
    
    Useful for repair workflows where we modify blocks and need
    to communicate changes back to the LLM.
    """
    from ..contracts import Spec, SelectExpr, JoinSpec, FilterSpec, OrderSpec
    
    select = []
    from_tables = []
    joins = []
    where = []
    group_by = []
    having = []
    order_by = []
    limit = None
    offset = None
    distinct = False
    
    # Track aggregations for merging into select
    agg_map = {}  # alias -> (func, column)
    
    for block in blocks:
        if isinstance(block, FromBlock):
            from_tables.append(block.table)
        
        elif isinstance(block, JoinBlock):
            if block.join_type == "CROSS":
                from_tables.append(block.table)
            else:
                joins.append(JoinSpec(
                    table=block.table,
                    join_type=block.join_type,
                    on_left=block.on_left,
                    on_right=block.on_right,
                ))
        
        elif isinstance(block, FilterBlock):
            where.append(FilterSpec(
                column=block.column,
                op=block.op,
                value=block.value,
                value_type=block.value_type,
            ))
        
        elif isinstance(block, GroupBlock):
            group_by = list(block.columns)
        
        elif isinstance(block, AggregateBlock):
            for agg in block.aggregations:
                func, col = agg[0], agg[1]
                alias = agg[2] if len(agg) > 2 else None
                agg_map[alias or col] = (func, col)
        
        elif isinstance(block, HavingBlock):
            having.append(FilterSpec(
                column=block.column,
                op=block.op,
                value=block.value,
            ))
        
        elif isinstance(block, SelectBlock):
            for i, col in enumerate(block.columns):
                alias = block.aliases[i] if i < len(block.aliases) else None
                
                # Check if this is an aggregation
                if col in agg_map:
                    func, agg_col = agg_map[col]
                    select.append(SelectExpr(
                        column=agg_col,
                        aggregation=func,
                        alias=alias or col,
                    ))
                else:
                    select.append(SelectExpr(
                        column=col,
                        alias=alias,
                    ))
        
        elif isinstance(block, DistinctBlock):
            distinct = True
        
        elif isinstance(block, OrderBlock):
            for i, col in enumerate(block.columns):
                direction = block.directions[i] if i < len(block.directions) else "ASC"
                nulls = block.nulls[i] if i < len(block.nulls) else None
                order_by.append(OrderSpec(
                    column=col,
                    direction=direction,
                    nulls=nulls,
                ))
        
        elif isinstance(block, LimitBlock):
            limit = block.limit
            offset = block.offset
    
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
    )
