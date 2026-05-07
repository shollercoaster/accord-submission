"""Block sequences - ordered collections of blocks with CTEs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, TYPE_CHECKING

from .base import Block, TypeError, ValidationError
from .signature import BlockSignature

if TYPE_CHECKING:
    from ..schema_types import SchemaGraph


@dataclass
class CTEBlock:
    """A Common Table Expression (CTE) - a named subquery."""
    name: str
    blocks: List[Block]
    signature: Optional[BlockSignature] = None  # Cached after type check
    
    def type_check(
        self,
        schema: "SchemaGraph",
        available_ctes: Optional[Dict[str, BlockSignature]] = None,
    ) -> BlockSignature:
        """Type check this CTE and return its signature."""
        sig = BlockSignature.empty()
        
        # If we have dependencies on other CTEs, they should be in available_ctes
        # For FROM <cte_name>, we'd need to handle this specially
        
        from .core import FromCTEBlock, JoinBlock

        for block in self.blocks:
            if isinstance(block, FromCTEBlock) and block.cte_signature is None and available_ctes:
                block.cte_signature = available_ctes.get(block.cte_name)
            if isinstance(block, JoinBlock) and block.source_is_cte and block.cte_signature is None and available_ctes:
                block.cte_signature = available_ctes.get(block.table)
            sig = block.transform(sig, schema)
        
        self.signature = sig
        return sig
    
    def render(self, dialect: str = "sqlite") -> str:
        """Render CTE as SQL."""
        parts = []
        for block in self.blocks:
            rendered = block.render(dialect)
            if rendered:
                parts.append(rendered)
        
        # Assemble SQL in correct order
        sql = self._assemble_sql(parts)
        return f"{self.name} AS ({sql})"
    
    def _assemble_sql(self, parts: List[str]) -> str:
        """Assemble SQL parts in correct clause order."""
        select_parts = []
        from_parts = []
        join_parts = []
        where_parts = []
        group_parts = []
        having_parts = []
        order_parts = []
        limit_parts = []
        distinct = False
        
        for part in parts:
            part_upper = part.upper()
            if part_upper.startswith("SELECT"):
                select_parts.append(part)
            elif part_upper == "DISTINCT":
                distinct = True
            elif part_upper.startswith("FROM"):
                from_parts.append(part)
            elif "JOIN" in part_upper:
                join_parts.append(part)
            elif part_upper.startswith("GROUP BY"):
                group_parts.append(part)
            elif part_upper.startswith("HAVING"):
                having_parts.append(part)
            elif part_upper.startswith("ORDER BY"):
                order_parts.append(part)
            elif part_upper.startswith("LIMIT"):
                limit_parts.append(part)
            elif any(op in part_upper for op in ["=", "<", ">", "IN", "LIKE", "IS NULL", "IS NOT NULL", "BETWEEN"]):
                where_parts.append(part)
        
        # Build SQL
        sql_parts = []
        
        if select_parts:
            select_clause = select_parts[0]
            if distinct:
                select_clause = select_clause.replace("SELECT", "SELECT DISTINCT", 1)
            sql_parts.append(select_clause)
        
        sql_parts.extend(from_parts)
        sql_parts.extend(join_parts)
        
        if where_parts:
            sql_parts.append(f"WHERE {' AND '.join(where_parts)}")
        
        sql_parts.extend(group_parts)
        sql_parts.extend(having_parts)
        sql_parts.extend(order_parts)
        sql_parts.extend(limit_parts)
        
        return "\n".join(sql_parts)


@dataclass
class BlockSequence:
    """Ordered sequence of blocks forming a query.
    
    A BlockSequence can include CTEs (WITH clause) and a main query.
    Type checking flows through the sequence, validating at each step.
    """
    blocks: List[Block] = field(default_factory=list)
    ctes: List[CTEBlock] = field(default_factory=list)
    schema: Optional["SchemaGraph"] = None
    
    # Cached signature after type checking (internal, not shared)
    _final_signature: Optional[BlockSignature] = field(default=None, repr=False)
    _cte_signatures: Dict[str, BlockSignature] = field(default_factory=dict, repr=False)
    
    def add(self, block: Block) -> "BlockSequence":
        """Add a block to the sequence."""
        self.blocks.append(block)
        self._final_signature = None  # Invalidate cache
        return self
    
    def add_cte(self, cte: CTEBlock) -> "BlockSequence":
        """Add a CTE."""
        self.ctes.append(cte)
        return self
    
    def type_check(self, schema: Optional["SchemaGraph"] = None) -> BlockSignature:
        """Type check entire sequence.
        
        Returns the final signature. Raises TypeError on first error.
        """
        schema = schema or self.schema
        if schema is None:
            raise ValueError("Schema required for type checking")
        
        # First, type check CTEs in dependency order
        self._cte_signatures = {}
        for cte in self.ctes:
            sig = cte.type_check(schema, self._cte_signatures)
            self._cte_signatures[cte.name] = sig
        
        # Then type check main query
        sig = BlockSignature.empty()
        from .core import FromCTEBlock, JoinBlock

        for i, block in enumerate(self.blocks):
            if isinstance(block, FromCTEBlock) and block.cte_signature is None:
                block.cte_signature = self._cte_signatures.get(block.cte_name)
            if isinstance(block, JoinBlock) and block.source_is_cte and block.cte_signature is None:
                block.cte_signature = self._cte_signatures.get(block.table)
            try:
                sig = block.transform(sig, schema)
            except TypeError as e:
                # Add block index context
                raise TypeError(
                    e.message,
                    block_name=f"{e.block_name} (block {i})",
                    suggestion=e.suggestion,
                ) from e
        
        self._final_signature = sig
        return sig
    
    def validate_all(self, schema: Optional["SchemaGraph"] = None) -> List[ValidationError]:
        """Validate and collect all errors (doesn't raise).
        
        Useful for collecting multiple errors before failing.
        """
        schema = schema or self.schema
        if schema is None:
            return [ValidationError("Schema required for validation")]
        
        errors = []
        sig = BlockSignature.empty()
        
        # Validate CTEs
        for cte in self.ctes:
            cte_sig = BlockSignature.empty()
            for j, block in enumerate(cte.blocks):
                block_errors = block.validate(cte_sig, schema)
                for err in block_errors:
                    err.block_name = f"CTE:{cte.name}/{err.block_name}"
                errors.extend(block_errors)
                try:
                    cte_sig = block.transform(cte_sig, schema)
                except TypeError:
                    pass
        
        # Validate main query
        from .core import FromCTEBlock, JoinBlock

        for i, block in enumerate(self.blocks):
            if isinstance(block, FromCTEBlock) and block.cte_signature is None:
                block.cte_signature = self._cte_signatures.get(block.cte_name)
            if isinstance(block, JoinBlock) and block.source_is_cte and block.cte_signature is None:
                block.cte_signature = self._cte_signatures.get(block.table)
            block_errors = block.validate(sig, schema)
            for err in block_errors:
                err.block_index = i
            errors.extend(block_errors)
            
            try:
                sig = block.transform(sig, schema)
            except TypeError:
                pass  # Continue to find more errors
        
        return errors
    
    def final_signature(self) -> BlockSignature:
        """Get cached final signature (call type_check first)."""
        if self._final_signature is None:
            raise ValueError("Call type_check() first")
        return self._final_signature
    
    def render(self, dialect: str = "sqlite") -> str:
        """Render the full SQL query."""
        parts = []
        
        # WITH clause for CTEs
        if self.ctes:
            cte_parts = [cte.render(dialect) for cte in self.ctes]
            parts.append(f"WITH {', '.join(cte_parts)}")
        
        # Main query
        main_parts = []
        for block in self.blocks:
            rendered = block.render(dialect)
            if rendered:
                main_parts.append(rendered)
        
        main_sql = self._assemble_main_sql(main_parts)
        parts.append(main_sql)
        
        return "\n".join(parts)
    
    def _assemble_main_sql(self, parts: List[str]) -> str:
        """Assemble main query parts in correct clause order."""
        select_parts = []
        agg_parts = []
        from_parts = []
        join_parts = []
        where_parts = []
        group_parts = []
        having_parts = []
        order_parts = []
        limit_parts = []
        window_parts = []
        distinct = False
        
        for part in parts:
            part_upper = part.upper().strip()
            if part_upper.startswith("SELECT"):
                select_parts.append(part)
            elif part_upper == "DISTINCT":
                distinct = True
            elif part_upper.startswith("FROM"):
                from_parts.append(part)
            elif "JOIN" in part_upper:
                join_parts.append(part)
            elif part_upper.startswith("GROUP BY"):
                group_parts.append(part)
            elif part_upper.startswith("HAVING"):
                having_parts.append(part)
            elif part_upper.startswith("ORDER BY"):
                order_parts.append(part)
            elif part_upper.startswith("LIMIT"):
                limit_parts.append(part)
            elif " OVER " in part_upper:
                window_parts.append(part)
            elif any(agg in part_upper for agg in ["COUNT(", "SUM(", "AVG(", "MIN(", "MAX("]):
                agg_parts.append(part)
            elif any(op in part_upper for op in ["=", "<", ">", "IN ", "LIKE", "IS NULL", "IS NOT NULL", "BETWEEN"]):
                where_parts.append(part)
        
        # Build SQL
        sql_parts = []
        
        # SELECT clause
        if select_parts:
            select_clause = select_parts[0]
            
            # Add aggregations and windows to SELECT
            if agg_parts or window_parts:
                extra_cols = agg_parts + window_parts
                # Insert after SELECT keyword
                select_clause = select_clause.replace(
                    "SELECT ",
                    "SELECT ",
                )
                # Append to column list
                if not select_clause.strip().endswith("SELECT"):
                    select_clause += ", " + ", ".join(extra_cols)
                else:
                    select_clause += " " + ", ".join(extra_cols)
            
            if distinct:
                select_clause = select_clause.replace("SELECT", "SELECT DISTINCT", 1)
            
            sql_parts.append(select_clause)
        elif agg_parts:
            # No explicit SELECT, build from aggregations
            sql_parts.append(f"SELECT {', '.join(agg_parts)}")
        
        sql_parts.extend(from_parts)
        sql_parts.extend(join_parts)
        
        if where_parts:
            sql_parts.append(f"WHERE {' AND '.join(where_parts)}")
        
        sql_parts.extend(group_parts)
        sql_parts.extend(having_parts)
        sql_parts.extend(order_parts)
        sql_parts.extend(limit_parts)
        
        return "\n".join(sql_parts)
    
    @classmethod
    def from_blocks(cls, *blocks: Block) -> "BlockSequence":
        """Create sequence from variable blocks."""
        return cls(blocks=list(blocks))
    
    def __rshift__(self, block: Block) -> "BlockSequence":
        """Add block with >> operator."""
        return self.add(block)
