"""Advanced blocks - Union, Window functions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

from .base import Block, TypeError
from .signature import BlockSignature, ColumnInfo
from ..schema_types import SQLType

if TYPE_CHECKING:
    from ..schema_types import SchemaGraph


@dataclass
class UnionBlock(Block):
    """UNION - combines result sets."""
    other_blocks: List[Block]  # Blocks representing the other SELECT
    union_type: str = "UNION"  # UNION, UNION ALL, INTERSECT, EXCEPT
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        # For UNION, we need to validate that all sides have compatible columns
        # In a simplified version, we just keep the first signature
        # Full implementation would execute other_blocks and compare
        
        # UNION preserves column structure
        return input_sig
    
    def render(self, dialect: str = "sqlite") -> str:
        # Note: Full rendering requires access to the other query
        return self.union_type


@dataclass
class WindowSpec:
    """Window function specification."""
    partition_by: List[str] = field(default_factory=list)
    order_by: List[str] = field(default_factory=list)
    order_directions: List[str] = field(default_factory=list)
    frame_type: Optional[str] = None  # ROWS, RANGE
    frame_start: Optional[str] = None  # UNBOUNDED PRECEDING, N PRECEDING, CURRENT ROW
    frame_end: Optional[str] = None    # CURRENT ROW, N FOLLOWING, UNBOUNDED FOLLOWING


@dataclass
class WindowBlock(Block):
    """Window function - analytics over partitions."""
    func: str  # ROW_NUMBER, RANK, DENSE_RANK, SUM, AVG, LAG, LEAD, etc.
    column: Optional[str] = None  # For SUM(column) OVER (...)
    alias: str = ""
    spec: WindowSpec = field(default_factory=WindowSpec)
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        # Validate partition/order columns exist
        for col in self.spec.partition_by:
            if not input_sig.has_column(col):
                raise TypeError(
                    f"PARTITION BY column '{col}' not found",
                    block_name=self.name,
                )
        
        for col in self.spec.order_by:
            if not input_sig.has_column(col):
                raise TypeError(
                    f"ORDER BY column '{col}' not found",
                    block_name=self.name,
                )
        
        # Validate function column if present
        if self.column and self.column != "*":
            if not input_sig.has_column(self.column):
                raise TypeError(
                    f"Window function column '{self.column}' not found",
                    block_name=self.name,
                )
        
        # Determine result type
        result_type = SQLType.INTEGER
        if self.func.upper() in ("AVG", "SUM"):
            result_type = SQLType.FLOAT
            if self.column:
                col_info = input_sig.get_column(self.column)
                if col_info:
                    result_type = col_info.sql_type
        elif self.func.upper() in ("LAG", "LEAD", "FIRST_VALUE", "LAST_VALUE"):
            if self.column:
                col_info = input_sig.get_column(self.column)
                if col_info:
                    result_type = col_info.sql_type
        
        # Add window column to signature
        output_name = self.alias or f"{self.func.lower()}_{self.column or 'row'}"
        new_columns = dict(input_sig.columns)
        new_columns[output_name] = ColumnInfo(
            name=output_name,
            sql_type=result_type,
            is_aggregated=False,  # Window functions don't aggregate grain
        )
        
        # Window functions don't change grain - one output per input row
        return BlockSignature(
            columns=new_columns,
            grain=input_sig.grain,
            tables=input_sig.tables,
            time=input_sig.time,
        )
    
    def render(self, dialect: str = "sqlite") -> str:
        # Build function call
        if self.column:
            func_call = f"{self.func}({self.column})"
        else:
            func_call = f"{self.func}()"
        
        # Build OVER clause
        over_parts = []
        
        if self.spec.partition_by:
            over_parts.append(f"PARTITION BY {', '.join(self.spec.partition_by)}")
        
        if self.spec.order_by:
            order_items = []
            for i, col in enumerate(self.spec.order_by):
                direction = self.spec.order_directions[i] if i < len(self.spec.order_directions) else "ASC"
                order_items.append(f"{col} {direction}")
            over_parts.append(f"ORDER BY {', '.join(order_items)}")
        
        if self.spec.frame_type:
            frame = f"{self.spec.frame_type} BETWEEN {self.spec.frame_start} AND {self.spec.frame_end}"
            over_parts.append(frame)
        
        over_clause = " ".join(over_parts)
        
        expr = f"{func_call} OVER ({over_clause})"
        if self.alias:
            expr += f" AS {self.alias}"
        
        return expr


@dataclass  
class SubqueryBlock(Block):
    """Subquery - inline (SELECT ...)."""
    inner_blocks: List[Block]  # The subquery's blocks
    alias: str = "subq"
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        # Execute inner blocks to get subquery signature
        sig = BlockSignature.empty()
        for block in self.inner_blocks:
            sig = block.transform(sig, schema)
        
        # Re-alias columns under subquery alias
        new_columns = {}
        for col_name, info in sig.columns.items():
            # Strip table prefix, add subquery alias
            base_name = col_name.split(".")[-1]
            new_name = f"{self.alias}.{base_name}"
            new_columns[new_name] = ColumnInfo(
                name=base_name,
                sql_type=info.sql_type,
                table=self.alias,
                is_aggregated=info.is_aggregated,
                is_grouped=info.is_grouped,
            )
        
        return BlockSignature(
            columns=new_columns,
            grain=sig.grain,
            tables=frozenset({self.alias}),
            time=sig.time,
        )
    
    def render(self, dialect: str = "sqlite") -> str:
        # Render inner blocks as SQL
        from .sequence import BlockSequence
        seq = BlockSequence(blocks=self.inner_blocks)
        inner_sql = seq.render(dialect)
        return f"({inner_sql}) AS {self.alias}"


@dataclass
class CaseBlock(Block):
    """CASE expression."""
    conditions: List[tuple]  # [(when_expr, then_expr), ...]
    else_expr: Optional[str] = None
    alias: str = "case_result"
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        # Add case column
        new_columns = dict(input_sig.columns)
        new_columns[self.alias] = ColumnInfo(
            name=self.alias,
            sql_type=SQLType.UNKNOWN,  # Type depends on THEN expressions
        )
        
        return BlockSignature(
            columns=new_columns,
            grain=input_sig.grain,
            tables=input_sig.tables,
            time=input_sig.time,
        )
    
    def render(self, dialect: str = "sqlite") -> str:
        parts = ["CASE"]
        for when_expr, then_expr in self.conditions:
            parts.append(f"WHEN {when_expr} THEN {then_expr}")
        if self.else_expr:
            parts.append(f"ELSE {self.else_expr}")
        parts.append(f"END AS {self.alias}")
        return " ".join(parts)
