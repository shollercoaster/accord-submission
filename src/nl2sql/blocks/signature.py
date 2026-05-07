"""Block signatures - typed inputs/outputs for blocks.

A BlockSignature captures what flows between blocks:
- Available columns with their types
- Grain (row-level identity) - both semantic and physical
- Time semantics (column, granularity, alignment)
- Tables in scope
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set

from ..schema_types import SQLType
from ..grain import Entity


@dataclass(frozen=True)
class ColumnInfo:
    """Information about a column in a signature."""
    name: str
    sql_type: SQLType
    table: Optional[str] = None      # Source table
    is_aggregated: bool = False      # Result of aggregation
    is_grouped: bool = False         # Part of GROUP BY
    from_derived: bool = False       # Comes from a derived relation (CTE/subquery)
    
    @property
    def qualified_name(self) -> str:
        if self.table:
            return f"{self.table}.{self.name}"
        return self.name


@dataclass(frozen=True)
class TimeSignature:
    """Time semantics for a block's output."""
    time_column: Optional[str] = None
    granularity: Optional[str] = None  # "timestamp", "date", "week", "month", "quarter", "year"
    is_aligned: bool = True            # Aligned to period boundaries?
    
    @classmethod
    def timeless(cls) -> "TimeSignature":
        return cls(None, None, True)
    
    @classmethod
    def from_column(cls, column: str, granularity: str) -> "TimeSignature":
        return cls(time_column=column, granularity=granularity, is_aligned=False)
    
    def is_compatible_with(self, other: "TimeSignature") -> tuple[bool, Optional[str]]:
        """Check if two time signatures are compatible for joining."""
        # Timeless is compatible with anything
        if self.time_column is None or other.time_column is None:
            return True, None
        
        # Same granularity is compatible
        if self.granularity == other.granularity:
            return True, None
        
        # Different granularities - return error
        return False, (
            f"Time granularity mismatch: {self.granularity} vs {other.granularity}. "
            f"Hint: Aggregate one side to match granularity."
        )


@dataclass(frozen=True)
class GrainSpec:
    """Grain specification with both semantic and physical representation.
    
    Semantic grain uses abstract entities (CUSTOMER, ORDER) - stable across schemas.
    Physical grain uses actual column names - schema-specific.
    """
    semantic: FrozenSet[Entity] = field(default_factory=frozenset)
    physical: FrozenSet[str] = field(default_factory=frozenset)
    
    @classmethod
    def scalar(cls) -> "GrainSpec":
        """Scalar grain - single row result."""
        return cls(frozenset(), frozenset())
    
    @classmethod
    def from_entities(cls, *entities: Entity) -> "GrainSpec":
        """Create grain from semantic entities."""
        return cls(semantic=frozenset(entities), physical=frozenset())
    
    @classmethod
    def from_columns(cls, columns: List[str], entity_map: Optional[Dict[str, Entity]] = None) -> "GrainSpec":
        """Create grain from physical columns, inferring entities if possible."""
        physical = frozenset(columns)
        semantic: FrozenSet[Entity] = frozenset()
        
        if entity_map:
            entities: Set[Entity] = set()
            for col in columns:
                col_lower = col.split(".")[-1].lower()
                if col_lower in entity_map:
                    entities.add(entity_map[col_lower])
                elif col_lower.endswith("_id"):
                    # Try to infer from _id suffix
                    prefix = col_lower[:-3]
                    for entity in Entity:
                        if entity.name.lower() == prefix:
                            entities.add(entity)
                            break
            semantic = frozenset(entities)
        
        return cls(semantic=semantic, physical=physical)
    
    def is_scalar(self) -> bool:
        return len(self.semantic) == 0 and len(self.physical) == 0
    
    def contains_column(self, col: str) -> bool:
        """Check if column is part of grain (for SELECT validation after GROUP BY)."""
        col_lower = col.lower()
        # Check physical columns
        for phys in self.physical:
            if col_lower == phys.lower() or col_lower == phys.split(".")[-1].lower():
                return True
        return False
    
    def union(self, other: "GrainSpec") -> "GrainSpec":
        """Combine grains (for joins)."""
        return GrainSpec(
            semantic=self.semantic | other.semantic,
            physical=self.physical | other.physical,
        )
    
    def __str__(self) -> str:
        if self.is_scalar():
            return "grain=scalar"
        if self.semantic:
            return f"grain={{{', '.join(e.name for e in self.semantic)}}}"
        return f"grain={{{', '.join(self.physical)}}}"


@dataclass(frozen=True)
class BlockSignature:
    """The type signature of a block's output.
    
    This flows between blocks and is used for type checking at composition.
    """
    columns: Dict[str, ColumnInfo] = field(default_factory=dict)
    grain: GrainSpec = field(default_factory=GrainSpec.scalar)
    tables: FrozenSet[str] = field(default_factory=frozenset)
    time: TimeSignature = field(default_factory=TimeSignature.timeless)
    
    def has_column(self, name: str) -> bool:
        """Check if column exists (handles qualified and unqualified names)."""
        name_lower = name.lower()
        for col_name in self.columns:
            if col_name.lower() == name_lower:
                return True
            # Check unqualified against qualified
            if "." in col_name and col_name.split(".")[-1].lower() == name_lower:
                return True
            if "." in name_lower and name_lower.split(".")[-1] == col_name.lower():
                return True
        return False
    
    def get_column(self, name: str) -> Optional[ColumnInfo]:
        """Get column info by name."""
        name_lower = name.lower()
        for col_name, info in self.columns.items():
            if col_name.lower() == name_lower:
                return info
            if "." in col_name and col_name.split(".")[-1].lower() == name_lower:
                return info
        return None
    
    def column_names(self) -> List[str]:
        """Get all column names."""
        return list(self.columns.keys())
    
    def with_columns(self, columns: Dict[str, ColumnInfo]) -> "BlockSignature":
        """Return new signature with replaced columns."""
        return BlockSignature(
            columns=dict(columns),  # Defensive copy
            grain=self.grain,
            tables=self.tables,
            time=self.time,
        )
    
    def with_grain(self, grain: GrainSpec) -> "BlockSignature":
        """Return new signature with replaced grain."""
        return BlockSignature(
            columns=dict(self.columns),  # Defensive copy
            grain=grain,
            tables=self.tables,
            time=self.time,
        )
    
    def with_tables(self, tables: FrozenSet[str]) -> "BlockSignature":
        """Return new signature with replaced tables."""
        return BlockSignature(
            columns=dict(self.columns),  # Defensive copy
            grain=self.grain,
            tables=tables,
            time=self.time,
        )
    
    def add_table(self, table: str) -> "BlockSignature":
        """Return new signature with added table."""
        return self.with_tables(self.tables | {table})
    
    def merge_columns(self, other: "BlockSignature") -> Dict[str, ColumnInfo]:
        """Merge columns from two signatures (for joins).
        
        Returns a new dict (safe to modify).
        Duplicates: keeps left side (self) column.
        """
        merged = dict(self.columns)  # Copy self
        for name, info in other.columns.items():
            if name not in merged:
                merged[name] = info
        return merged
    
    @classmethod
    def empty(cls) -> "BlockSignature":
        """Create empty signature (starting point)."""
        return cls()
    
    def __str__(self) -> str:
        cols = ", ".join(self.columns.keys())[:50]
        if len(self.columns) > 5:
            cols = f"{cols}... ({len(self.columns)} cols)"
        return f"Sig(cols=[{cols}], {self.grain}, tables={set(self.tables)})"
