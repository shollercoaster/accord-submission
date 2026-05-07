"""Model registry for multi-model NL2SQL pipeline.

Provides role-based model assignment with fallback chains.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional, TYPE_CHECKING

from .prompt_format import PromptFormat, CHAT_FORMAT
from .utils import extract_json  # Reuse robust implementation

if TYPE_CHECKING:
    from .usage import UsageTracker

logger = logging.getLogger(__name__)


class ModelRole(Enum):
    """Roles that models can fulfill in the pipeline."""

    REASONER = "reasoner"  # Spec building, planning, repair reasoning
    SQL_GENERATOR = "sql_generator"  # SQL candidate generation
    VERIFIER = "verifier"  # Result verification
    REPAIR = "repair"  # SQL repair


@dataclass
class ModelCapabilities:
    """Capabilities of a model."""

    json_mode: bool = True  # Native JSON output support
    sql_specialist: bool = False  # Fine-tuned for SQL (outputs raw SQL)
    reasoning: bool = False  # Chain-of-thought capability
    fast: bool = False  # Low latency


@dataclass
class ModelCost:
    """Cost configuration for a model."""

    input_cost_per_1k: float = 0.0
    output_cost_per_1k: float = 0.0


@dataclass
class ModelProvider:
    """A model provider with completion capabilities.

    Thread-safe: all completion methods are protected by a lock.
    """

    model_id: str  # Unique ID for caching
    complete_fn: Callable[[str], str]  # (prompt) -> response
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)
    cost: ModelCost = field(default_factory=ModelCost)
    prompt_format: PromptFormat = field(default_factory=lambda: CHAT_FORMAT)
    tracker: Optional["UsageTracker"] = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # Optional: native system prompt handler (for APIs that support it)
    complete_with_system_fn: Optional[Callable[[str, str], str]] = None

    def complete(self, prompt: str) -> str:
        """Thread-safe completion with response parsing."""
        with self._lock:
            logger.debug("llm request model=%s prompt=%s", self.model_id, prompt)
            raw = self.complete_fn(prompt)
            logger.debug("llm response model=%s response=%s", self.model_id, raw)
            return self.prompt_format.parse_response(raw)

    def complete_raw(self, prompt: str) -> str:
        """Thread-safe completion without response parsing."""
        with self._lock:
            logger.debug("llm raw request model=%s prompt=%s", self.model_id, prompt)
            raw = self.complete_fn(prompt)
            logger.debug("llm raw response model=%s response=%s", self.model_id, raw)
            return raw

    def complete_with_system(self, system: str, user: str) -> str:
        """Complete with separate system and user prompts.

        Uses native system prompt support if available,
        otherwise uses prompt_format to combine them.
        """
        with self._lock:
            logger.debug(
                "llm request model=%s system=%s user=%s",
                self.model_id,
                system,
                user,
            )
            if self.complete_with_system_fn is not None:
                raw = self.complete_with_system_fn(system, user)
            else:
                # Use prompt_format to combine system + user
                formatted = self.prompt_format.format_prompt(system, user)
                raw = self.complete_fn(formatted)
            logger.debug("llm response model=%s response=%s", self.model_id, raw)
            return self.prompt_format.parse_response(raw)

    def complete_json(self, prompt: str) -> Dict[str, Any]:
        """Complete and parse JSON response.

        Uses native JSON mode if available, with fuzzy fallback.
        """
        response = self.complete(prompt)

        if self.capabilities.json_mode:
            # Try native parsing first
            try:
                return json.loads(response)
            except json.JSONDecodeError:
                pass

        # Fuzzy fallback for all models
        return extract_json(response)

    def complete_sql(self, prompt: str) -> str:
        """Complete and extract SQL from response.

        For SQL specialist models, prompt_format.parse_response()
        handles extraction of SQL from markdown blocks etc.
        """
        return self.complete(prompt)


@dataclass
class ModelRegistry:
    """Registry mapping roles to model providers.

    Supports fallback chains: role → REASONER → default.
    """

    providers: Dict[ModelRole, ModelProvider] = field(default_factory=dict)
    default: Optional[ModelProvider] = None
    _single_model: bool = False  # True if created via from_llm_client/single_model

    def register(self, role: ModelRole, provider: ModelProvider) -> None:
        """Register a provider for a role."""
        self.providers[role] = provider

    def get(self, role: ModelRole) -> Optional[ModelProvider]:
        """Get provider for role, or None if not registered."""
        return self.providers.get(role)

    def require(self, role: ModelRole) -> ModelProvider:
        """Get provider for role, raise if not found."""
        provider = self.providers.get(role)
        if provider is None:
            raise ValueError(f"No provider registered for {role}")
        return provider

    def get_with_fallback(self, role: ModelRole) -> ModelProvider:
        """Get provider with fallback chain: role → REASONER → default.

        Raises ValueError if no provider available.
        """
        # Try exact role
        provider = self.providers.get(role)
        if provider is not None:
            return provider

        # Fallback to REASONER (unless already asking for REASONER)
        if role != ModelRole.REASONER:
            reasoner = self.providers.get(ModelRole.REASONER)
            if reasoner is not None:
                if self._single_model:
                    logger.debug("falling back from %s to REASONER", role.value)
                else:
                    logger.warning("falling back from %s to REASONER", role.value)
                return reasoner

        # Fallback to default
        if self.default is not None:
            if self._single_model:
                logger.debug("falling back from %s to default", role.value)
            else:
                logger.warning("falling back from %s to default", role.value)
            return self.default

        raise ValueError(f"No provider for {role.value} and no fallback available")

    @classmethod
    def from_llm_client(cls, llm) -> "ModelRegistry":
        """Create registry from existing LLMClient for backward compatibility.

        The client becomes the default provider for all roles.

        Note: This assumes json_mode=True and uses ChatFormat.
        For specialist models, create ModelProvider directly with
        appropriate capabilities and prompt_format.
        """
        provider = ModelProvider(
            model_id=getattr(llm, "name", "unknown"),
            complete_fn=llm.complete,
            capabilities=ModelCapabilities(json_mode=True),
            cost=ModelCost(),
            prompt_format=CHAT_FORMAT,
            tracker=getattr(llm, "tracker", None),
        )
        registry = cls(default=provider, _single_model=True)
        # Register as REASONER so fallback works
        registry.register(ModelRole.REASONER, provider)
        return registry

    @classmethod
    def single_model(cls, provider: ModelProvider) -> "ModelRegistry":
        """Create registry with single provider for all roles."""
        registry = cls(default=provider)
        for role in ModelRole:
            registry.register(role, provider)
        return registry
