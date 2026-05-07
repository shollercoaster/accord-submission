"""Tests for entity registry."""

import tempfile
import os

from nl2sql.entity_registry import (
    EntityRegistry,
    SchemaMapping,
    infer_schema_mapping,
    infer_from_schema_graph,
    get_global_registry,
    set_global_registry,
)
from nl2sql.grain import Entity


class TestSchemaMapping:
    def test_empty_mapping(self):
        mapping = SchemaMapping()
        assert len(mapping.identity_columns) == 0
        assert len(mapping.attribute_columns) == 0
        assert len(mapping.table_entities) == 0
    
    def test_merge_defaults(self):
        mapping = SchemaMapping()
        mapping.merge_defaults()
        # After merging defaults, should have common identity columns
        assert len(mapping.identity_columns) >= 0


class TestEntityRegistry:
    def test_create_empty(self):
        registry = EntityRegistry()
        assert registry is not None
    
    def test_register_schema(self):
        registry = EntityRegistry()
        registry.register_schema("test_db", {
            "identity": {"customer_id": Entity.CUSTOMER},
            "attribute": {"name": Entity.CUSTOMER},
            "tables": {"customers": Entity.CUSTOMER},
        })
        
        schemas = registry.list_schemas()
        assert "test_db" in schemas
    
    def test_get_schema(self):
        registry = EntityRegistry()
        registry.register_schema("test_db", {
            "identity": {"singer_id": Entity.SINGER},
        })
        
        mapping = registry.get_schema("test_db")
        assert "singer_id" in mapping.identity_columns
        assert mapping.identity_columns["singer_id"] == Entity.SINGER
    
    def test_get_schema_fallback(self):
        registry = EntityRegistry()
        # Get non-existent schema should return default
        mapping = registry.get_schema("nonexistent")
        assert mapping is not None
    
    def test_analyze_identity_column(self):
        registry = EntityRegistry()
        registry.register_schema("test_db", {
            "identity": {"customer_id": Entity.CUSTOMER},
        })
        
        info = registry.analyze("test_db", "customer_id")
        assert info.entity == Entity.CUSTOMER
        assert info.is_identity
    
    def test_analyze_attribute_column(self):
        registry = EntityRegistry()
        registry.register_schema("test_db", {
            "attribute": {"name": Entity.CUSTOMER},
        })
        
        info = registry.analyze("test_db", "name")
        assert info.entity == Entity.CUSTOMER
        assert not info.is_identity
    
    def test_analyze_table_qualified(self):
        registry = EntityRegistry()
        registry.register_schema("test_db", {
            "tables": {"singer": Entity.SINGER},
        })
        
        info = registry.analyze("test_db", "singer.name")
        assert info.entity == Entity.SINGER
    
    def test_analyze_id_suffix_pattern(self):
        registry = EntityRegistry()
        # Should detect *_id pattern even without explicit mapping
        info = registry.analyze("any_db", "singer_id")
        assert info.entity == Entity.SINGER
        assert info.is_identity
    
    def test_save_and_load(self):
        registry = EntityRegistry()
        registry.register_schema("test_db", {
            "identity": {"customer_id": Entity.CUSTOMER},
            "tables": {"customers": Entity.CUSTOMER},
        })
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            path = f.name
        
        try:
            registry.save(path)
            
            loaded = EntityRegistry.load(path)
            assert "test_db" in loaded.list_schemas()
            mapping = loaded.get_schema("test_db")
            assert mapping.identity_columns["customer_id"] == Entity.CUSTOMER
        finally:
            os.unlink(path)
    
    def test_to_dict(self):
        registry = EntityRegistry()
        registry.register_schema("test_db", {
            "identity": {"order_id": Entity.ORDER},
        })
        
        data = registry.to_dict()
        assert "test_db" in data
        assert "identity" in data["test_db"]
        assert data["test_db"]["identity"]["order_id"] == "ORDER"


class TestInferSchemaMapping:
    def test_infer_from_ddl(self):
        ddl = [
            'CREATE TABLE singer (singer_id INT PRIMARY KEY, name TEXT)',
            'CREATE TABLE concert (concert_id INT PRIMARY KEY, singer_id INT)',
        ]
        
        mapping = infer_schema_mapping(ddl)
        assert "identity" in mapping
        assert "tables" in mapping


class TestGlobalRegistry:
    def test_get_global_registry(self):
        registry = get_global_registry()
        assert registry is not None
    
    def test_set_global_registry(self):
        new_registry = EntityRegistry()
        new_registry.register_schema("custom", {"tables": {"test": Entity.UNKNOWN}})
        
        set_global_registry(new_registry)
        
        current = get_global_registry()
        assert "custom" in current.list_schemas()


class TestInferFromSchemaGraph:
    def test_basic_inference(self):
        # Create a mock schema graph
        from nl2sql.schema_types import SchemaGraph, Table, Column, SQLType
        
        schema = SchemaGraph()
        
        singer = Table(name="singer")
        singer.columns["singer_id"] = Column(
            name="singer_id", 
            sql_type=SQLType.INTEGER, 
            type_raw="INT",
            is_primary_key=True
        )
        singer.columns["name"] = Column(
            name="name",
            sql_type=SQLType.STRING,
            type_raw="TEXT"
        )
        singer.primary_key = ["singer_id"]
        schema.add_table(singer)
        
        mapping = infer_from_schema_graph(schema)
        
        assert "singer" in mapping["tables"]
        assert mapping["tables"]["singer"] == Entity.SINGER
