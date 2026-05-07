"""Base block class and error types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, TYPE_CHECKING, Union

from .signature import BlockSignature

if TYPE_CHECKING:
    from ..schema_types import SchemaGraph


class BlockError(Exception):
    """Base exception for block errors."""
    pass


class TypeError(BlockError):
    """Type checking error at block composition."""
    
    def __init__(
        self, 
        message: str, 
        block_name: str = "",
        suggestion: str = "",
    ):
        self.message = message
        self.block_name = block_name
        self.suggestion = suggestion
        super().__init__(self._format_message())
    
    def _format_message(self) -> str:
        parts = [self.message]
        if self.block_name:
            parts.insert(0, f"[{self.block_name}]")
        if self.suggestion:
            parts.append(f"Hint: {self.suggestion}")
        return " ".join(parts)


@dataclass
class ValidationError:
    """A single validation error with context."""
    message: str
    block_index: int = -1
    block_name: str = ""
    severity: str = "error"  # "error" or "warning"
    suggestion: str = ""
    
    def __str__(self) -> str:
        prefix = f"[{self.severity.upper()}]"
        if self.block_name:
            prefix += f" {self.block_name}"
        if self.block_index >= 0:
            prefix += f" (block {self.block_index})"
        
        msg = f"{prefix}: {self.message}"
        if self.suggestion:
            msg += f" Hint: {self.suggestion}"
        return msg


@dataclass
class Block(ABC):
    """Base class for composable query blocks.
    
    Each block represents a SQL operation that transforms a signature.
    Blocks are composed into BlockSequences and type-checked at composition.
    """
    
    @property
    def name(self) -> str:
        """Human-readable name for error messages."""
        return self.__class__.__name__
    
    @abstractmethod
    def transform(
        self, 
        input_sig: BlockSignature, 
        schema: "SchemaGraph",
    ) -> BlockSignature:
        """Transform input signature to output signature.
        
        This is where type checking happens. Raises TypeError if the
        transformation is invalid given the input.
        
        Args:
            input_sig: The signature from the previous block
            schema: The database schema for validation
            
        Returns:
            The output signature after this block's operation
            
        Raises:
            TypeError: If the operation is invalid for the input
        """
        pass
    
    @abstractmethod
    def render(self, dialect: str = "sqlite") -> str:
        """Render this block to a SQL fragment.
        
        Args:
            dialect: SQL dialect (sqlite, postgresql, mysql, etc.)
            
        Returns:
            SQL fragment for this block's operation
        """
        pass
    
    def validate(
        self, 
        input_sig: BlockSignature, 
        schema: "SchemaGraph",
    ) -> List[ValidationError]:
        """Validate this block without raising.
        
        Returns list of errors/warnings instead of raising.
        Useful for collecting all errors before failing.
        """
        errors = []
        try:
            self.transform(input_sig, schema)
        except TypeError as e:
            errors.append(ValidationError(
                message=e.message,
                block_name=self.name,
                suggestion=e.suggestion,
            ))
        return errors
    
    def __rshift__(self, other: "Block") -> "BlockPair":
        """Compose blocks with >> operator."""
        return BlockPair(self, other)


@dataclass
class BlockPair:
    """Two blocks composed together. Used for >> chaining."""
    left: Union[Block, "BlockPair"]
    right: Union[Block, "BlockPair"]
    
    def __rshift__(self, other: Block) -> "BlockPair":
        """Continue chaining."""
        return BlockPair(self, other)
    
    def to_list(self) -> List[Block]:
        """Flatten to list of blocks."""
        result = []
        if isinstance(self.left, BlockPair):
            result.extend(self.left.to_list())
        else:
            result.append(self.left)
        if isinstance(self.right, BlockPair):
            result.extend(self.right.to_list())
        else:
            result.append(self.right)
        return result
