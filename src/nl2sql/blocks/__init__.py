"""Typed query blocks - composable building blocks for SQL queries.

This module provides a typed query algebra where:
- Queries are compositions of fine-grained blocks
- Each block has typed inputs/outputs (columns, grain, time)
- Type checking happens at composition boundaries
- Blocks can be assembled into BlockSequences with CTEs
"""

from .signature import BlockSignature, ColumnInfo, TimeSignature, GrainSpec
from .base import Block, BlockError, TypeError as BlockTypeError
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
from .advanced import UnionBlock, WindowBlock, WindowSpec, SubqueryBlock, CaseBlock
from .sequence import BlockSequence, CTEBlock
from .decompose import decompose_to_blocks

__all__ = [
    # Signature
    "BlockSignature",
    "ColumnInfo", 
    "TimeSignature",
    "GrainSpec",
    # Base
    "Block",
    "BlockError",
    "BlockTypeError",
    # Core blocks
    "FromBlock",
    "FromCTEBlock",
    "JoinBlock", 
    "FilterBlock",
    "GroupBlock",
    "AggregateBlock",
    "SelectBlock",
    "OrderBlock",
    "LimitBlock",
    "DistinctBlock",
    "HavingBlock",
    # Advanced blocks
    "UnionBlock",
    "WindowBlock",
    "WindowSpec",
    "SubqueryBlock",
    "CaseBlock",
    # Sequence
    "BlockSequence",
    "CTEBlock",
    # Decomposition
    "decompose_to_blocks",
]
