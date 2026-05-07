"""Prompt formatting for different model types.

Handles model-specific prompt formatting and response parsing.
Critical for specialist models (XiYanSQL, OmniSQL) that don't use chat format.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


class PromptFormat(ABC):
    """Base class for prompt formatting strategies."""
    
    @abstractmethod
    def format_prompt(self, system: Optional[str], user: str) -> str:
        """Format system and user prompts into model's expected format."""
        ...
    
    @abstractmethod
    def parse_response(self, raw: str) -> str:
        """Extract relevant content from model response."""
        ...
    
    @abstractmethod
    def supports_json_mode(self) -> bool:
        """Whether model reliably outputs JSON."""
        ...


@dataclass
class ChatFormat(PromptFormat):
    """Standard chat format for OpenAI, Anthropic, and most instruct models.
    
    System prompts are handled by the API's messages parameter,
    so format_prompt just returns the user content.
    """
    
    def format_prompt(self, system: Optional[str], user: str) -> str:
        # For chat APIs, system is handled separately via messages
        # This is used when falling back to single-prompt mode
        if system:
            return f"{system}\n\n{user}"
        return user
    
    def parse_response(self, raw: str) -> str:
        return raw.strip()
    
    def supports_json_mode(self) -> bool:
        return True


@dataclass
class InstructFormat(PromptFormat):
    """### Instruction / ### Response format for specialist models.
    
    Used by models fine-tuned with instruction-following format.
    """
    instruction_tag: str = "### Instruction"
    response_tag: str = "### Response"
    
    def format_prompt(self, system: Optional[str], user: str) -> str:
        parts = []
        if system:
            parts.append(system)
        parts.append(f"{self.instruction_tag}\n{user}\n\n{self.response_tag}")
        return "\n\n".join(parts)
    
    def parse_response(self, raw: str) -> str:
        # Extract content after response tag if present
        if self.response_tag in raw:
            return raw.split(self.response_tag, 1)[1].strip()
        return raw.strip()
    
    def supports_json_mode(self) -> bool:
        return False  # Specialist models typically output raw SQL


@dataclass
class XiYanSQLFormat(InstructFormat):
    """XiYanSQL-specific format.
    
    XiYanSQL outputs SQL directly, often wrapped in ```sql blocks.
    Uses the standard instruction format but with SQL-specific parsing.
    """
    
    def __init__(self):
        super().__init__()
    
    def parse_response(self, raw: str) -> str:
        sql = super().parse_response(raw)
        # Remove markdown SQL blocks
        sql = re.sub(r"^```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"^```\s*", "", sql)
        sql = re.sub(r"\s*```$", "", sql)
        return sql.strip()
    
    def supports_json_mode(self) -> bool:
        return False


@dataclass
class OmniSQLFormat(InstructFormat):
    """OmniSQL-specific format.
    
    Similar to XiYanSQL but may have different response patterns.
    """
    
    def __init__(self):
        super().__init__()
    
    def parse_response(self, raw: str) -> str:
        sql = super().parse_response(raw)
        # OmniSQL may output with or without code blocks
        sql = re.sub(r"^```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"^```\s*", "", sql)
        sql = re.sub(r"\s*```$", "", sql)
        # Remove any trailing explanation
        lines = sql.split("\n")
        sql_lines = []
        for line in lines:
            # Stop at explanation markers
            if line.strip().startswith("--") and "explanation" in line.lower():
                break
            if line.strip().lower().startswith("explanation:"):
                break
            sql_lines.append(line)
        return "\n".join(sql_lines).strip()
    
    def supports_json_mode(self) -> bool:
        return False


# Default format instances for convenience
CHAT_FORMAT = ChatFormat()
INSTRUCT_FORMAT = InstructFormat()
XIYAN_SQL_FORMAT = XiYanSQLFormat()
OMNI_SQL_FORMAT = OmniSQLFormat()
