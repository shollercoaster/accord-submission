"""Entity registry for per-schema semantic mapping.

This module provides a registry that maps database-specific column names
to semantic entities. This enables reusable modules that work across
different schemas.

Example:
    Database A: customer_id, cust_name, cust_country
    Database B: CustomerID, Name, Country
    
    Both map to Entity.CUSTOMER with appropriate identity/attribute roles.

Usage:
    registry = EntityRegistry()
    registry.register_schema("singer_db", {
        "identity": {"singer_id": Entity.SINGER, "stadium_id": Entity.STADIUM},
        "attribute": {"name": Entity.SINGER, "country": Entity.SINGER},
    })
    
    # Later, use this registry when validating
    info = registry.analyze("singer_db", "singer.name")
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .grain import Entity, ColumnInfo, IDENTITY_COLUMNS, ATTRIBUTE_COLUMNS, TABLE_ENTITY_MAP

logger = logging.getLogger("nl2sql")


@dataclass
class SchemaMapping:
    """Column to entity mapping for a specific schema."""
    identity_columns: Dict[str, Entity] = field(default_factory=dict)
    attribute_columns: Dict[str, Entity] = field(default_factory=dict)
    table_entities: Dict[str, Entity] = field(default_factory=dict)
    
    def merge_defaults(self) -> None:
        """Merge with default mappings (schema-specific takes precedence)."""
        for col, entity in IDENTITY_COLUMNS.items():
            if col not in self.identity_columns:
                self.identity_columns[col] = entity
        for col, entity in ATTRIBUTE_COLUMNS.items():
            if col not in self.attribute_columns:
                self.attribute_columns[col] = entity
        for table, entity in TABLE_ENTITY_MAP.items():
            if table not in self.table_entities:
                self.table_entities[table] = entity


class EntityRegistry:
    """Registry of entity mappings per schema/database."""
    
    def __init__(self):
        self._schemas: Dict[str, SchemaMapping] = {}
        self._default = SchemaMapping()
        self._default.merge_defaults()
    
    def register_schema(
        self,
        schema_name: str,
        mapping: Dict[str, Dict[str, Entity]],
        merge_defaults: bool = True,
    ) -> None:
        """Register entity mappings for a schema.
        
        Args:
            schema_name: Identifier for the schema (e.g., database name)
            mapping: Dict with keys "identity", "attribute", "tables"
            merge_defaults: Whether to include default mappings
        """
        schema_mapping = SchemaMapping(
            identity_columns=mapping.get("identity", {}),
            attribute_columns=mapping.get("attribute", {}),
            table_entities=mapping.get("tables", {}),
        )
        if merge_defaults:
            schema_mapping.merge_defaults()
        
        self._schemas[schema_name] = schema_mapping
        logger.debug("registered schema '%s' with %d identity, %d attribute columns",
                    schema_name,
                    len(schema_mapping.identity_columns),
                    len(schema_mapping.attribute_columns))
    
    def get_schema(self, schema_name: str) -> SchemaMapping:
        """Get mapping for a schema, falling back to defaults."""
        return self._schemas.get(schema_name, self._default)
    
    def analyze(self, schema_name: str, column: str) -> ColumnInfo:
        """Analyze a column using schema-specific mappings.
        
        Args:
            schema_name: The schema/database name
            column: Column name, optionally with table prefix
        
        Returns:
            ColumnInfo with entity and identity/attribute role
        """
        mapping = self.get_schema(schema_name)
        
        # Parse table.column format
        parts = column.lower().strip().split(".")
        col_name = parts[-1]
        table_name = parts[0] if len(parts) > 1 else None
        
        # Check identity columns first
        if col_name in mapping.identity_columns:
            return ColumnInfo(column, mapping.identity_columns[col_name], is_identity=True)
        
        # Check for _id pattern
        if col_name.endswith("_id"):
            prefix = col_name[:-3]
            for entity in Entity:
                if entity.name.lower() == prefix:
                    return ColumnInfo(column, entity, is_identity=True)
        
        # Table prefix takes precedence for ambiguous columns
        if table_name and table_name in mapping.table_entities:
            return ColumnInfo(column, mapping.table_entities[table_name], is_identity=False)
        
        # Check attribute columns
        if col_name in mapping.attribute_columns:
            return ColumnInfo(column, mapping.attribute_columns[col_name], is_identity=False)
        
        # Unknown
        return ColumnInfo(column, Entity.UNKNOWN, is_identity=False)
    
    def list_schemas(self) -> List[str]:
        """List all registered schemas."""
        return list(self._schemas.keys())
    
    def to_dict(self) -> Dict:
        """Export registry to dict (for serialization)."""
        result = {}
        for name, mapping in self._schemas.items():
            result[name] = {
                "identity": {k: v.name for k, v in mapping.identity_columns.items()},
                "attribute": {k: v.name for k, v in mapping.attribute_columns.items()},
                "tables": {k: v.name for k, v in mapping.table_entities.items()},
            }
        return result
    
    def save(self, path: str) -> None:
        """Save registry to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info("saved entity registry to %s", path)
    
    @classmethod
    def load(cls, path: str) -> "EntityRegistry":
        """Load registry from JSON file."""
        registry = cls()
        if not os.path.exists(path):
            logger.warning("entity registry file not found: %s", path)
            return registry
        
        with open(path) as f:
            data = json.load(f)
        
        for schema_name, mapping_data in data.items():
            mapping = {
                "identity": {k: Entity[v] for k, v in mapping_data.get("identity", {}).items()},
                "attribute": {k: Entity[v] for k, v in mapping_data.get("attribute", {}).items()},
                "tables": {k: Entity[v] for k, v in mapping_data.get("tables", {}).items()},
            }
            registry.register_schema(schema_name, mapping, merge_defaults=True)
        
        logger.info("loaded entity registry from %s with %d schemas", path, len(registry._schemas))
        return registry


def infer_schema_mapping(
    table_ddls: List[str],
    schema_name: str = "inferred",
) -> Dict[str, Dict[str, Entity]]:
    """Infer entity mappings from table DDL statements.
    
    This is a heuristic that tries to automatically detect:
    - Identity columns (primary keys, *_id columns)
    - Table-to-entity mappings
    - Attribute columns based on table context
    
    Args:
        table_ddls: List of CREATE TABLE statements
        schema_name: Name for the inferred schema
    
    Returns:
        Mapping dict suitable for register_schema()
    """
    identity = {}
    attribute = {}
    tables = {}
    
    for ddl in table_ddls:
        ddl_lower = ddl.lower()
        
        # Extract table name
        import re
        table_match = re.search(r'create\s+table\s+[`"\[]?(\w+)[`"\]]?', ddl_lower)
        if not table_match:
            continue
        
        table_name = table_match.group(1)
        
        # Try to map table to entity
        for entity in Entity:
            if entity.name.lower() == table_name or entity.name.lower() + "s" == table_name:
                tables[table_name] = entity
                break
        
        # Extract columns
        # Look for patterns like: column_name TYPE [PRIMARY KEY]
        col_pattern = re.compile(r'[`"\[]?(\w+)[`"\]]?\s+\w+[^,)]*(?:primary\s+key)?', re.IGNORECASE)
        
        for match in col_pattern.finditer(ddl):
            col_name = match.group(1).lower()
            is_pk = "primary key" in match.group(0).lower()
            
            # Skip common non-entity columns
            if col_name in ("id", "created_at", "updated_at"):
                continue
            
            # Identity column detection
            if is_pk or col_name.endswith("_id"):
                prefix = col_name[:-3] if col_name.endswith("_id") else col_name
                for entity in Entity:
                    if entity.name.lower() == prefix:
                        identity[col_name] = entity
                        break
            
            # Attribute column - associate with table's entity
            elif table_name in tables:
                attribute[col_name] = tables[table_name]
    
    return {
        "identity": identity,
        "attribute": attribute,
        "tables": tables,
    }


def infer_from_schema_graph(schema_graph) -> Dict[str, Dict[str, Entity]]:
    """Infer entity mappings from a parsed SchemaGraph.
    
    This is more accurate than DDL parsing as it uses the fully parsed schema.
    
    Args:
        schema_graph: A SchemaGraph from schema_types.py
    
    Returns:
        Mapping dict suitable for register_schema()
    """
    identity = {}
    attribute = {}
    tables = {}
    
    for table_name, table in schema_graph.tables.items():
        table_lower = table_name.lower()
        
        # Try to map table to entity
        table_entity = None
        for entity in Entity:
            entity_lower = entity.name.lower()
            # Match: singer -> SINGER, singers -> SINGER, user -> USER, users -> USER
            if entity_lower == table_lower or entity_lower + "s" == table_lower or entity_lower == table_lower.rstrip("s"):
                tables[table_lower] = entity
                table_entity = entity
                break
        
        # Process columns
        for col_name, col in table.columns.items():
            col_lower = col_name.lower()
            
            # Primary key columns are identity
            if col.is_primary_key:
                if col_lower.endswith("_id"):
                    prefix = col_lower[:-3]
                    for entity in Entity:
                        if entity.name.lower() == prefix:
                            identity[col_lower] = entity
                            break
                elif table_entity:
                    identity[col_lower] = table_entity
            
            # Foreign key columns are identity (reference other entities)
            elif col_lower.endswith("_id"):
                prefix = col_lower[:-3]
                for entity in Entity:
                    if entity.name.lower() == prefix:
                        identity[col_lower] = entity
                        break
            
            # Other columns are attributes
            elif table_entity and col_lower not in ("created_at", "updated_at", "deleted_at"):
                attribute[col_lower] = table_entity
    
    return {
        "identity": identity,
        "attribute": attribute,
        "tables": tables,
    }


def auto_register_schema(
    registry: EntityRegistry,
    schema_name: str,
    schema_graph,
    merge_defaults: bool = True,
) -> None:
    """Automatically register a schema by inferring mappings from SchemaGraph.
    
    Args:
        registry: The EntityRegistry to register with
        schema_name: Name for this schema
        schema_graph: Parsed SchemaGraph
        merge_defaults: Whether to merge with default mappings
    """
    mapping = infer_from_schema_graph(schema_graph)
    registry.register_schema(schema_name, mapping, merge_defaults=merge_defaults)
    logger.info(
        "auto-registered schema '%s': %d tables, %d identity, %d attribute columns",
        schema_name,
        len(mapping["tables"]),
        len(mapping["identity"]),
        len(mapping["attribute"]),
    )


# Global registry instance
_global_registry: Optional[EntityRegistry] = None


def get_global_registry() -> EntityRegistry:
    """Get or create the global entity registry."""
    global _global_registry
    if _global_registry is None:
        _global_registry = EntityRegistry()
    return _global_registry


def set_global_registry(registry: EntityRegistry) -> None:
    """Set the global entity registry."""
    global _global_registry
    _global_registry = registry
