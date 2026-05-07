"""Grain tracking for query modules.

Grain represents the "row-level identity" of a relation:
- grain={customer} means one row per customer
- grain={customer, day} means one row per customer per day
- grain={} (empty) means scalar/single row

This catches composition bugs like:
- Selecting non-grouped columns after aggregation
- Joining relations with incompatible grains
- Feeding {customer, day} into a module expecting {customer}

Key distinction:
- **Identity columns** define grain (e.g., customer_id, singer_id)
- **Attribute columns** belong to an entity (e.g., customer.name, singer.country)

When grain={singer}, selecting singer.name is OK (attribute of singer).
When grain={singer}, selecting stadium.name is ERROR (different entity).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import FrozenSet, List, Optional, Dict


class Entity(Enum):
    """Semantic entities that can form grain.
    
    These are abstract - they map to actual columns per schema.
    E.g., CUSTOMER might be 'customer_id', 'cust_id', 'CustomerID' depending on DB.
    """
    # Common entities
    CUSTOMER = auto()
    ORDER = auto()
    PRODUCT = auto()
    USER = auto()
    ACCOUNT = auto()
    TRANSACTION = auto()
    
    # Time entities (these are special - they're often grain dimensions)
    DATE = auto()
    MONTH = auto()
    YEAR = auto()
    TIMESTAMP = auto()
    
    # Domain-specific (extend as needed)
    SINGER = auto()
    CONCERT = auto()
    STADIUM = auto()
    SONG = auto()
    
    # Fallback for unmapped columns
    UNKNOWN = auto()


@dataclass(frozen=True)
class Grain:
    """The grain (row-level identity) of a relation.
    
    Examples:
        Grain.scalar() - single row (e.g., SELECT COUNT(*))
        Grain.of(Entity.CUSTOMER) - one row per customer
        Grain.of(Entity.CUSTOMER, Entity.DATE) - one row per customer per day
    """
    entities: FrozenSet[Entity] = field(default_factory=frozenset)
    
    @classmethod
    def scalar(cls) -> "Grain":
        """Empty grain = scalar/single row result."""
        return cls(frozenset())
    
    @classmethod
    def of(cls, *entities: Entity) -> "Grain":
        """Create grain from entities."""
        return cls(frozenset(entities))
    
    @classmethod
    def unknown(cls) -> "Grain":
        """Unknown grain - should trigger validation warning."""
        return cls(frozenset({Entity.UNKNOWN}))
    
    def is_scalar(self) -> bool:
        return len(self.entities) == 0
    
    def is_unknown(self) -> bool:
        return Entity.UNKNOWN in self.entities
    
    def is_subset_of(self, other: "Grain") -> bool:
        """Check if this grain is coarser than or equal to other.
        
        {customer} is subset of {customer, day} - you can aggregate from finer to coarser.
        """
        return self.entities.issubset(other.entities)
    
    def union(self, other: "Grain") -> "Grain":
        """Grain after joining two relations."""
        return Grain(self.entities | other.entities)
    
    def __str__(self) -> str:
        if self.is_scalar():
            return "grain={}"
        names = sorted(e.name.lower() for e in self.entities)
        return f"grain={{{', '.join(names)}}}"


@dataclass
class GrainError:
    """A grain validation error."""
    message: str
    severity: str = "error"  # "error" or "warning"
    
    def __str__(self) -> str:
        return f"[{self.severity.upper()}] {self.message}"


@dataclass
class GrainValidationResult:
    """Result of grain validation."""
    valid: bool
    errors: List[GrainError] = field(default_factory=list)
    inferred_grain: Optional[Grain] = None
    
    def __str__(self) -> str:
        if self.valid:
            return f"OK: {self.inferred_grain}"
        return "\n".join(str(e) for e in self.errors)


@dataclass(frozen=True)
class ColumnInfo:
    """Information about a column's relationship to entities."""
    column: str
    entity: Entity                    # Which entity this column belongs to
    is_identity: bool                 # True if this column defines the entity's grain
    
    def __str__(self) -> str:
        role = "identity" if self.is_identity else "attribute"
        return f"{self.column} ({self.entity.name}, {role})"


# Identity columns - these DEFINE the grain
# Format: column_name -> Entity
IDENTITY_COLUMNS: Dict[str, Entity] = {
    # Customer-related
    "customer_id": Entity.CUSTOMER,
    "cust_id": Entity.CUSTOMER,
    "customerid": Entity.CUSTOMER,
    
    # Order-related
    "order_id": Entity.ORDER,
    "orderid": Entity.ORDER,
    
    # Product-related
    "product_id": Entity.PRODUCT,
    "productid": Entity.PRODUCT,
    
    # User-related
    "user_id": Entity.USER,
    "userid": Entity.USER,
    
    # Singer domain (Spider)
    "singer_id": Entity.SINGER,
    "concert_id": Entity.CONCERT,
    "stadium_id": Entity.STADIUM,
    "song_id": Entity.SONG,
    
    # Time (identity for time-based grain)
    "date": Entity.DATE,
    "day": Entity.DATE,
    "month": Entity.MONTH,
    "year": Entity.YEAR,
}

# Attribute columns - these BELONG TO an entity but don't define grain
# Format: column_name -> Entity it belongs to
ATTRIBUTE_COLUMNS: Dict[str, Entity] = {
    # Customer attributes
    "customer_name": Entity.CUSTOMER,
    
    # Singer attributes (Spider domain)
    "name": Entity.SINGER,      # Context-dependent, but common in singer table
    "age": Entity.SINGER,
    "country": Entity.SINGER,   # Singer's country, not a separate entity
    "song_name": Entity.SONG,
    "song_release_year": Entity.SONG,
    
    # Stadium attributes
    "capacity": Entity.STADIUM,
    "average": Entity.STADIUM,  # Average attendance
    "lowest": Entity.STADIUM,
    "highest": Entity.STADIUM,
    
    # Concert attributes
    "concert_name": Entity.CONCERT,
    "theme": Entity.CONCERT,
}

# Table to Entity mapping - for inferring entity from table prefix
TABLE_ENTITY_MAP: Dict[str, Entity] = {
    "singer": Entity.SINGER,
    "singers": Entity.SINGER,
    "concert": Entity.CONCERT,
    "concerts": Entity.CONCERT,
    "stadium": Entity.STADIUM,
    "stadiums": Entity.STADIUM,
    "song": Entity.SONG,
    "songs": Entity.SONG,
    "customer": Entity.CUSTOMER,
    "customers": Entity.CUSTOMER,
    "order": Entity.ORDER,
    "orders": Entity.ORDER,
    "product": Entity.PRODUCT,
    "products": Entity.PRODUCT,
    "user": Entity.USER,
    "users": Entity.USER,
}


def analyze_column(
    column: str,
    custom_identity: Optional[Dict[str, Entity]] = None,
    custom_attribute: Optional[Dict[str, Entity]] = None,
) -> ColumnInfo:
    """Analyze a column to determine its entity and role.
    
    Args:
        column: Column name, optionally with table prefix (e.g., "singer.name")
        custom_identity: Custom identity column mappings
        custom_attribute: Custom attribute column mappings
    
    Returns:
        ColumnInfo with entity and identity/attribute classification
    """
    # Parse table.column format
    parts = column.lower().strip().split(".")
    col_name = parts[-1]
    table_name = parts[0] if len(parts) > 1 else None
    
    # Check custom mappings first
    if custom_identity and col_name in custom_identity:
        return ColumnInfo(column, custom_identity[col_name], is_identity=True)
    if custom_attribute and col_name in custom_attribute:
        return ColumnInfo(column, custom_attribute[col_name], is_identity=False)
    
    # Check identity columns (these are unambiguous)
    if col_name in IDENTITY_COLUMNS:
        return ColumnInfo(column, IDENTITY_COLUMNS[col_name], is_identity=True)
    
    # Check for _id pattern (unambiguous)
    if col_name.endswith("_id"):
        prefix = col_name[:-3]
        for entity in Entity:
            if entity.name.lower() == prefix:
                return ColumnInfo(column, entity, is_identity=True)
    
    # TABLE PREFIX TAKES PRECEDENCE over generic attribute columns
    # This handles cases like stadium.name vs singer.name
    if table_name and table_name in TABLE_ENTITY_MAP:
        return ColumnInfo(column, TABLE_ENTITY_MAP[table_name], is_identity=False)
    
    # Check attribute columns (only if no table prefix)
    if col_name in ATTRIBUTE_COLUMNS:
        return ColumnInfo(column, ATTRIBUTE_COLUMNS[col_name], is_identity=False)
    
    # Unknown
    return ColumnInfo(column, Entity.UNKNOWN, is_identity=False)


def column_to_entity(column: str, custom_map: Optional[dict] = None) -> Entity:
    """Map a column name to a semantic entity (legacy interface)."""
    info = analyze_column(column, custom_identity=custom_map)
    return info.entity


def columns_to_grain(columns: List[str], custom_map: Optional[dict] = None) -> Grain:
    """Convert a list of column names to a Grain (only identity columns count)."""
    entities = set()
    for col in columns:
        info = analyze_column(col, custom_identity=custom_map)
        if info.is_identity and info.entity != Entity.UNKNOWN:
            entities.add(info.entity)
    
    if not entities:
        return Grain.unknown()
    
    return Grain(frozenset(entities))
