"""Core SQL blocks - From, Join, Filter, Group, Aggregate, Select, Order, Limit, Distinct, Having."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

from .base import Block, TypeError
from .signature import BlockSignature, ColumnInfo, GrainSpec, TimeSignature
from ..schema_types import SQLType
from ..grain import Entity

if TYPE_CHECKING:
    from ..schema_types import SchemaGraph


# Time-related column patterns for inference
TIME_COLUMN_PATTERNS = {
    "timestamp": "timestamp",
    "created_at": "timestamp",
    "updated_at": "timestamp",
    "date": "date",
    "day": "date",
    "order_date": "date",
    "event_date": "date",
    "week": "week",
    "month": "month",
    "quarter": "quarter",
    "year": "year",
}


def _infer_time_signature(columns: dict) -> TimeSignature:
    """Infer time signature from columns."""
    for col_name in columns:
        col_lower = col_name.split(".")[-1].lower()
        if col_lower in TIME_COLUMN_PATTERNS:
            return TimeSignature.from_column(col_name, TIME_COLUMN_PATTERNS[col_lower])
    return TimeSignature.timeless()


def _infer_entity_from_table(table_name: str) -> Optional[Entity]:
    """Try to map table name to entity."""
    table_lower = table_name.lower()
    for entity in Entity:
        entity_lower = entity.name.lower()
        # Match: singer -> SINGER, singers -> SINGER
        if entity_lower == table_lower or entity_lower + "s" == table_lower:
            return entity
        if entity_lower == table_lower.rstrip("s"):
            return entity
    return None


@dataclass
class FromBlock(Block):
    """Introduces a table - starting point for queries."""
    table: str
    alias: Optional[str] = None
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        # Validate table exists
        if self.table not in schema.tables:
            raise TypeError(
                f"Table '{self.table}' does not exist in schema",
                block_name=self.name,
                suggestion=f"Available tables: {', '.join(schema.tables.keys())[:100]}",
            )
        
        table_info = schema.tables[self.table]
        table_alias = self.alias or self.table
        
        # Build columns from schema
        columns = {}
        for col_name, col in table_info.columns.items():
            qualified = f"{table_alias}.{col_name}"
            columns[qualified] = ColumnInfo(
                name=col_name,
                sql_type=col.sql_type,
                table=table_alias,
            )
        
        # Infer grain from primary key
        entity = _infer_entity_from_table(self.table)
        if entity:
            grain = GrainSpec.from_entities(entity)
            # Add physical PK columns
            if table_info.primary_key:
                pk_cols = [f"{table_alias}.{pk}" for pk in table_info.primary_key]
                grain = GrainSpec(
                    semantic=grain.semantic,
                    physical=frozenset(pk_cols),
                )
        else:
            grain = GrainSpec.from_columns(
                [f"{table_alias}.{pk}" for pk in table_info.primary_key] if table_info.primary_key else []
            )
        
        # Infer time
        time_sig = _infer_time_signature(columns)
        
        return BlockSignature(
            columns=columns,
            grain=grain,
            tables=frozenset({table_alias}),
            time=time_sig,
        )
    
    def render(self, dialect: str = "sqlite") -> str:
        if self.alias and self.alias != self.table:
            return f"FROM {self.table} AS {self.alias}"
        return f"FROM {self.table}"


@dataclass
class FromCTEBlock(Block):
    """References a CTE as the FROM source."""
    cte_name: str
    alias: Optional[str] = None
    cte_signature: Optional[BlockSignature] = None  # Injected at decomposition time
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        if self.cte_signature is None:
            raise TypeError(
                f"CTE '{self.cte_name}' signature not provided",
                block_name=self.name,
                suggestion="Ensure CTE is defined before referencing it",
            )
        
        table_alias = self.alias or self.cte_name
        
        # Re-alias columns under the alias
        columns = {}
        for col_name, info in self.cte_signature.columns.items():
            # Strip old table prefix, add new alias
            base_name = col_name.split(".")[-1]
            new_name = f"{table_alias}.{base_name}"
            columns[new_name] = ColumnInfo(
                name=base_name,
                sql_type=info.sql_type,
                table=table_alias,
                is_aggregated=info.is_aggregated,
                is_grouped=info.is_grouped,
                from_derived=True,
            )
        
        return BlockSignature(
            columns=columns,
            grain=self.cte_signature.grain,
            tables=frozenset({table_alias}),
            time=self.cte_signature.time,
        )
    
    def render(self, dialect: str = "sqlite") -> str:
        if self.alias and self.alias != self.cte_name:
            return f"FROM {self.cte_name} AS {self.alias}"
        return f"FROM {self.cte_name}"


@dataclass
class JoinBlock(Block):
    """JOIN - combines two relations."""
    table: str
    join_type: str = "INNER"  # INNER, LEFT, RIGHT, FULL
    on_left: str = ""
    on_right: str = ""
    alias: Optional[str] = None
    source_is_cte: bool = False
    cte_signature: Optional[BlockSignature] = None
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        # Validate ON columns exist
        if self.on_left and not input_sig.has_column(self.on_left):
            raise TypeError(
                f"JOIN column '{self.on_left}' not found in left side",
                block_name=self.name,
                suggestion=f"Available columns: {', '.join(input_sig.column_names())[:100]}",
            )

        table_alias = self.alias or self.table

        if self.source_is_cte:
            if self.cte_signature is None:
                raise TypeError(
                    f"CTE '{self.table}' signature not provided for JOIN",
                    block_name=self.name,
                    suggestion="Ensure dependent CTEs are defined before joining them",
                )
            new_columns = {}
            for col_name, info in self.cte_signature.columns.items():
                base_name = col_name.split(".")[-1]
                qualified = f"{table_alias}.{base_name}"
                new_columns[qualified] = ColumnInfo(
                    name=base_name,
                    sql_type=info.sql_type,
                    table=table_alias,
                    is_aggregated=info.is_aggregated,
                    is_grouped=info.is_grouped,
                    from_derived=True,
                )

            if self.on_right and not any(
                col.split(".")[-1].lower() == self.on_right.split(".")[-1].lower()
                for col in self.cte_signature.columns
            ):
                raise TypeError(
                    f"JOIN column '{self.on_right}' not found in CTE '{self.table}'",
                    block_name=self.name,
                )

            merged_columns = dict(input_sig.columns)
            merged_columns.update(new_columns)
            new_grain = input_sig.grain.union(self.cte_signature.grain)
        else:
            # Validate table exists
            if self.table not in schema.tables:
                raise TypeError(
                    f"JOIN table '{self.table}' does not exist",
                    block_name=self.name,
                    suggestion=f"Available tables: {', '.join(schema.tables.keys())[:100]}",
                )

            table_info = schema.tables[self.table]

            # Build columns from join table
            new_columns = {}
            for col_name, col in table_info.columns.items():
                qualified = f"{table_alias}.{col_name}"
                new_columns[qualified] = ColumnInfo(
                    name=col_name,
                    sql_type=col.sql_type,
                    table=table_alias,
                )

            # Validate right column exists
            if self.on_right:
                right_col = self.on_right.split(".")[-1]
                if right_col not in table_info.columns:
                    raise TypeError(
                        f"JOIN column '{self.on_right}' not found in table '{self.table}'",
                        block_name=self.name,
                    )

            # Merge columns
            merged_columns = dict(input_sig.columns)
            merged_columns.update(new_columns)

            # Infer grain from join
            right_entity = _infer_entity_from_table(self.table)
            if right_entity:
                right_grain = GrainSpec.from_entities(right_entity)
            else:
                right_grain = GrainSpec()

            new_grain = input_sig.grain.union(right_grain)
        
        # Check time compatibility (warning level - don't fail JOINs for this)
        # Time mismatches are caught more precisely at GROUP BY and aggregation
        # right_time = _infer_time_signature(new_columns)
        # compatible, err = input_sig.time.is_compatible_with(right_time)
        # if not compatible:
        #     logger.warning("JOIN time mismatch: %s", err)
        
        return BlockSignature(
            columns=merged_columns,
            grain=new_grain,
            tables=input_sig.tables | {table_alias},
            time=input_sig.time,  # Keep left side's time
        )
    
    def render(self, dialect: str = "sqlite") -> str:
        table_ref = self.table
        if self.alias and self.alias != self.table:
            table_ref = f"{self.table} AS {self.alias}"
        
        on_clause = ""
        if self.on_left and self.on_right:
            on_clause = f" ON {self.on_left} = {self.on_right}"
        
        return f"{self.join_type} JOIN {table_ref}{on_clause}"


@dataclass
class FilterBlock(Block):
    """WHERE clause - filters rows without changing grain."""
    column: str
    op: str
    value: str
    value_type: str = "literal"  # literal, column, subquery
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        # Validate column exists
        if not input_sig.has_column(self.column):
            raise TypeError(
                f"Filter column '{self.column}' not found",
                block_name=self.name,
                suggestion=f"Available columns: {', '.join(input_sig.column_names())[:100]}",
            )
        
        # Filter doesn't change signature
        return input_sig
    
    def render(self, dialect: str = "sqlite") -> str:
        if self.op.upper() in ("IS NULL", "IS NOT NULL"):
            return f"{self.column} {self.op}"
        
        if self.value_type == "literal":
            # Quote strings, leave numbers bare
            if self.value.replace(".", "").replace("-", "").isdigit():
                return f"{self.column} {self.op} {self.value}"
            elif self.value.startswith("("):
                return f"{self.column} {self.op} {self.value}"
            else:
                return f"{self.column} {self.op} '{self.value}'"
        else:
            return f"{self.column} {self.op} {self.value}"


@dataclass
class GroupBlock(Block):
    """GROUP BY - changes grain to grouped columns."""
    columns: List[str]
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        if not self.columns:
            raise TypeError(
                "GROUP BY requires at least one column",
                block_name=self.name,
            )
        
        # Validate all columns exist
        for col in self.columns:
            if not input_sig.has_column(col):
                raise TypeError(
                    f"GROUP BY column '{col}' not found",
                    block_name=self.name,
                    suggestion=f"Available columns: {', '.join(input_sig.column_names())[:100]}",
                )
        
        # Mark grouped columns
        new_columns = {}
        for col_name, info in input_sig.columns.items():
            is_grouped = any(
                col_name.lower() == gc.lower() or 
                col_name.split(".")[-1].lower() == gc.split(".")[-1].lower()
                for gc in self.columns
            )
            new_columns[col_name] = ColumnInfo(
                name=info.name,
                sql_type=info.sql_type,
                table=info.table,
                is_aggregated=info.is_aggregated,
                is_grouped=is_grouped,
            )
        
        # CRITICAL: Grain changes to grouped columns
        new_grain = GrainSpec.from_columns(self.columns)
        
        # Check if grouping by time column - update time signature
        time_sig = input_sig.time
        for col in self.columns:
            col_lower = col.split(".")[-1].lower()
            if col_lower in TIME_COLUMN_PATTERNS:
                time_sig = TimeSignature(
                    time_column=col,
                    granularity=TIME_COLUMN_PATTERNS[col_lower],
                    is_aligned=True,  # GROUP BY aligns to boundaries
                )
                break
        
        return BlockSignature(
            columns=new_columns,
            grain=new_grain,
            tables=input_sig.tables,
            time=time_sig,
        )
    
    def render(self, dialect: str = "sqlite") -> str:
        return f"GROUP BY {', '.join(self.columns)}"


@dataclass
class AggregateBlock(Block):
    """Aggregation - adds aggregate columns."""
    aggregations: List[tuple]  # [(func, column, alias), ...]
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        new_columns = dict(input_sig.columns)
        
        for agg in self.aggregations:
            func, col, alias = agg[0], agg[1], agg[2] if len(agg) > 2 else None
            
            # Validate column exists (except for COUNT(*))
            if col != "*" and not input_sig.has_column(col):
                raise TypeError(
                    f"Aggregate column '{col}' not found",
                    block_name=self.name,
                    suggestion=f"Available columns: {', '.join(input_sig.column_names())[:100]}",
                )
            
            # Determine result type
            result_type = SQLType.INTEGER if func.upper() == "COUNT" else SQLType.FLOAT
            if col != "*":
                col_info = input_sig.get_column(col)
                if col_info and func.upper() in ("MIN", "MAX"):
                    result_type = col_info.sql_type
            
            # Add aggregated column
            output_name = alias or f"{func.lower()}_{col.replace('.', '_').replace('*', 'all')}"
            new_columns[output_name] = ColumnInfo(
                name=output_name,
                sql_type=result_type,
                is_aggregated=True,
            )
        
        return BlockSignature(
            columns=new_columns,
            grain=input_sig.grain,
            tables=input_sig.tables,
            time=input_sig.time,
        )
    
    def render(self, dialect: str = "sqlite") -> str:
        parts = []
        for agg in self.aggregations:
            func, col = agg[0], agg[1]
            alias = agg[2] if len(agg) > 2 else None
            
            if func.upper() == "COUNT_DISTINCT":
                expr = f"COUNT(DISTINCT {col})"
            else:
                expr = f"{func}({col})"
            
            if alias:
                expr = f"{expr} AS {alias}"
            parts.append(expr)
        
        return ", ".join(parts)


@dataclass
class SelectBlock(Block):
    """SELECT - project specific columns."""
    columns: List[str]  # Column names or expressions
    aliases: List[Optional[str]] = field(default_factory=list)
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        new_columns = {}
        
        for i, col in enumerate(self.columns):
            alias = self.aliases[i] if i < len(self.aliases) else None
            
            # Handle SELECT *
            if col == "*":
                for col_name, info in input_sig.columns.items():
                    new_columns[col_name] = info
                continue
            
            # Validate column exists
            if not input_sig.has_column(col):
                # Check if it's an aggregated column
                col_info = input_sig.get_column(col)
                if col_info is None:
                    raise TypeError(
                        f"SELECT column '{col}' not found",
                        block_name=self.name,
                        suggestion=f"Available columns: {', '.join(input_sig.column_names())[:100]}",
                    )
            
            col_info = input_sig.get_column(col)
            
            # After GROUP BY, non-aggregated columns must be in GROUP BY
            # Check if we've had a GROUP BY by looking for grouped columns
            has_group_by = any(c.is_grouped for c in input_sig.columns.values())
            has_group_by = any(c.is_grouped and not c.from_derived for c in input_sig.columns.values())
            
            if has_group_by:
                if col_info and not col_info.is_aggregated and not col_info.is_grouped:
                    raise TypeError(
                        f"Cannot SELECT '{col}': not in GROUP BY and not aggregated",
                        block_name=self.name,
                        suggestion=f"Add '{col}' to GROUP BY, or use an aggregation like MAX({col})",
                    )
            
            output_name = alias or col
            if col_info:
                new_columns[output_name] = ColumnInfo(
                    name=col_info.name,
                    sql_type=col_info.sql_type,
                    table=col_info.table,
                    is_aggregated=col_info.is_aggregated,
                    is_grouped=col_info.is_grouped,
                )
            else:
                new_columns[output_name] = ColumnInfo(
                    name=output_name,
                    sql_type=SQLType.UNKNOWN,
                )
        
        return BlockSignature(
            columns=new_columns,
            grain=input_sig.grain,
            tables=input_sig.tables,
            time=input_sig.time,
        )
    
    def render(self, dialect: str = "sqlite") -> str:
        parts = []
        for i, col in enumerate(self.columns):
            alias = self.aliases[i] if i < len(self.aliases) else None
            if alias and alias != col:
                parts.append(f"{col} AS {alias}")
            else:
                parts.append(col)
        return f"SELECT {', '.join(parts)}"


@dataclass
class OrderBlock(Block):
    """ORDER BY - sorts results."""
    columns: List[str]
    directions: List[str] = field(default_factory=list)  # ASC, DESC
    nulls: List[Optional[str]] = field(default_factory=list)  # FIRST, LAST
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        # Validate columns exist
        for col in self.columns:
            if not input_sig.has_column(col):
                raise TypeError(
                    f"ORDER BY column '{col}' not found",
                    block_name=self.name,
                    suggestion=f"Available columns: {', '.join(input_sig.column_names())[:100]}",
                )
        
        # ORDER BY doesn't change signature
        return input_sig
    
    def render(self, dialect: str = "sqlite") -> str:
        parts = []
        for i, col in enumerate(self.columns):
            direction = self.directions[i] if i < len(self.directions) else "ASC"
            nulls = self.nulls[i] if i < len(self.nulls) else None
            
            expr = f"{col} {direction}"
            if nulls:
                expr += f" NULLS {nulls}"
            parts.append(expr)
        
        return f"ORDER BY {', '.join(parts)}"


@dataclass
class LimitBlock(Block):
    """LIMIT - restricts result count."""
    limit: int
    offset: Optional[int] = None
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        if self.limit < 0:
            raise TypeError(
                f"LIMIT must be non-negative, got {self.limit}",
                block_name=self.name,
            )
        # LIMIT doesn't change signature
        return input_sig
    
    def render(self, dialect: str = "sqlite") -> str:
        if self.offset:
            return f"LIMIT {self.limit} OFFSET {self.offset}"
        return f"LIMIT {self.limit}"


@dataclass
class DistinctBlock(Block):
    """SELECT DISTINCT - deduplicates rows."""
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        # After DISTINCT, grain becomes all selected columns
        all_cols = list(input_sig.columns.keys())
        new_grain = GrainSpec.from_columns(all_cols)
        
        return BlockSignature(
            columns=input_sig.columns,
            grain=new_grain,
            tables=input_sig.tables,
            time=input_sig.time,
        )
    
    def render(self, dialect: str = "sqlite") -> str:
        return "DISTINCT"


@dataclass
class HavingBlock(Block):
    """HAVING - filters after GROUP BY."""
    column: str
    op: str
    value: str
    
    def transform(self, input_sig: BlockSignature, schema: "SchemaGraph") -> BlockSignature:
        # HAVING must reference aggregated columns or group columns
        col_info = input_sig.get_column(self.column)
        
        if col_info is None:
            raise TypeError(
                f"HAVING column '{self.column}' not found",
                block_name=self.name,
            )
        
        if not col_info.is_aggregated and not col_info.is_grouped:
            raise TypeError(
                f"HAVING column '{self.column}' must be aggregated or in GROUP BY",
                block_name=self.name,
                suggestion=f"Use an aggregate function like SUM({self.column}) or add to GROUP BY",
            )
        
        # HAVING doesn't change signature
        return input_sig
    
    def render(self, dialect: str = "sqlite") -> str:
        if self.value.replace(".", "").replace("-", "").isdigit():
            return f"HAVING {self.column} {self.op} {self.value}"
        return f"HAVING {self.column} {self.op} '{self.value}'"
