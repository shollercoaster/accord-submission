from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from .usage import UsageTracker
from .utils import extract_json

logger = logging.getLogger("nl2sql")


@dataclass(frozen=True)
class LLMClient:
    complete_fn: Callable[[str], str]
    name: str = "custom"
    tracker: Optional[UsageTracker] = None

    def complete(self, prompt: str) -> str:
        logger.debug("llm request model=%s prompt=%s", self.name, prompt)
        response = self.complete_fn(prompt)
        logger.debug("llm response model=%s response=%s", self.name, response)
        return response

    def complete_json(self, prompt: str) -> Dict[str, Any]:
        return extract_json(self.complete(prompt))
