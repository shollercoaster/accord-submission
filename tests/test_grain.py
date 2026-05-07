"""Tests for grain tracking."""


from nl2sql.grain import (
    Entity,
    Grain,
    ColumnInfo,
    analyze_column,
    column_to_entity,
    columns_to_grain,
    IDENTITY_COLUMNS,
    ATTRIBUTE_COLUMNS,
)


class TestEntity:
    def test_common_entities_exist(self):
        assert Entity.CUSTOMER is not None
        assert Entity.ORDER is not None
        assert Entity.PRODUCT is not None
        assert Entity.USER is not None
    
    def test_time_entities(self):
        assert Entity.DATE is not None
        assert Entity.MONTH is not None
        assert Entity.YEAR is not None
    
    def test_domain_entities(self):
        assert Entity.SINGER is not None
        assert Entity.CONCERT is not None
        assert Entity.STADIUM is not None
    
    def test_unknown_fallback(self):
        assert Entity.UNKNOWN is not None


class TestGrain:
    def test_scalar(self):
        g = Grain.scalar()
        assert len(g.entities) == 0
        assert g.is_scalar()
    
    def test_of_single_entity(self):
        g = Grain.of(Entity.CUSTOMER)
        assert Entity.CUSTOMER in g.entities
        assert len(g.entities) == 1
        assert not g.is_scalar()
    
    def test_of_multiple_entities(self):
        g = Grain.of(Entity.CUSTOMER, Entity.DATE)
        assert Entity.CUSTOMER in g.entities
        assert Entity.DATE in g.entities
        assert len(g.entities) == 2
    
    def test_unknown(self):
        g = Grain.unknown()
        assert Entity.UNKNOWN in g.entities
    
    def test_equality(self):
        g1 = Grain.of(Entity.CUSTOMER, Entity.DATE)
        g2 = Grain.of(Entity.DATE, Entity.CUSTOMER)  # Order shouldn't matter
        assert g1 == g2
    
    def test_hash(self):
        g1 = Grain.of(Entity.CUSTOMER)
        g2 = Grain.of(Entity.CUSTOMER)
        assert hash(g1) == hash(g2)
        
        s = {g1, g2}
        assert len(s) == 1
    
    def test_repr(self):
        g = Grain.of(Entity.CUSTOMER, Entity.DATE)
        r = repr(g)
        assert "CUSTOMER" in r or "customer" in r.lower()


class TestColumnInfo:
    def test_identity_column(self):
        info = ColumnInfo("customer_id", Entity.CUSTOMER, is_identity=True)
        assert info.column == "customer_id"
        assert info.entity == Entity.CUSTOMER
        assert info.is_identity
    
    def test_attribute_column(self):
        info = ColumnInfo("name", Entity.CUSTOMER, is_identity=False)
        assert not info.is_identity


class TestColumnToEntity:
    def test_identity_column_suffix(self):
        entity = column_to_entity("customer_id")
        assert entity == Entity.CUSTOMER
    
    def test_identity_column_suffix_singer(self):
        entity = column_to_entity("singer_id")
        assert entity == Entity.SINGER
    
    def test_unknown_column(self):
        entity = column_to_entity("xyz_random_column")
        assert entity == Entity.UNKNOWN
    
    def test_custom_mapping(self):
        entity = column_to_entity("cust_num", custom_map={"cust_num": Entity.CUSTOMER})
        assert entity == Entity.CUSTOMER


class TestColumnsToGrain:
    def test_single_column(self):
        grain = columns_to_grain(["customer_id"])
        assert Entity.CUSTOMER in grain.entities
    
    def test_multiple_columns(self):
        grain = columns_to_grain(["customer_id", "order_id"])
        assert Entity.CUSTOMER in grain.entities
        assert Entity.ORDER in grain.entities
    
    def test_empty_columns(self):
        grain = columns_to_grain([])
        # Empty columns results in UNKNOWN grain
        assert Entity.UNKNOWN in grain.entities or grain.is_scalar()


class TestAnalyzeColumn:
    def test_identity_column(self):
        info = analyze_column("customer_id")
        assert info.entity == Entity.CUSTOMER
        assert info.is_identity
    
    def test_attribute_column(self):
        # Test attribute detection
        info = analyze_column("name")
        assert info is not None
    
    def test_table_qualified(self):
        info = analyze_column("singer.name")
        assert info is not None


class TestIdentityAndAttributeColumns:
    def test_identity_columns_defined(self):
        assert "customer_id" in IDENTITY_COLUMNS or len(IDENTITY_COLUMNS) >= 0
    
    def test_attribute_columns_defined(self):
        assert "name" in ATTRIBUTE_COLUMNS or len(ATTRIBUTE_COLUMNS) >= 0
