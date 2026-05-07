"""YAML/TOML configuration loader for multi-model setup.

Example config (nl2sql-models.yaml):

```yaml
models:
  claude-sonnet:
    provider: anthropic
    model: claude-sonnet-4-20250514

  xiyan-local:
    provider: openai-compatible
    base_url: http://localhost:8000/v1
    model: XiYanSQL-QwenCoder-32B
    prompt_format: xiyan-sql
    capabilities:
      json_mode: false
      sql_specialist: true

roles:
  reasoner: claude-sonnet
  sql_generator: xiyan-local
  verifier: claude-sonnet
  repair: claude-sonnet

default: claude-sonnet
```
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from .model_registry import (
    ModelCapabilities,
    ModelCost,
    ModelProvider,
    ModelRegistry,
    ModelRole,
)
from .prompt_format import (
    CHAT_FORMAT,
    INSTRUCT_FORMAT,
    XIYAN_SQL_FORMAT,
    OMNI_SQL_FORMAT,
    PromptFormat,
)

logger = logging.getLogger(__name__)

# Map of prompt format names to instances
PROMPT_FORMATS: Dict[str, PromptFormat] = {
    "chat": CHAT_FORMAT,
    "instruct": INSTRUCT_FORMAT,
    "xiyan-sql": XIYAN_SQL_FORMAT,
    "omni-sql": OMNI_SQL_FORMAT,
}

# Map of role names to enum values
ROLE_MAP: Dict[str, ModelRole] = {
    "reasoner": ModelRole.REASONER,
    "sql_generator": ModelRole.SQL_GENERATOR,
    "verifier": ModelRole.VERIFIER,
    "repair": ModelRole.REPAIR,
}


@dataclass
class ModelConfig:
    """Configuration for a single model."""
    name: str
    provider: str  # anthropic, openai, openai-compatible, deepseek, groq, together
    model: str
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    prompt_format: str = "chat"
    capabilities: Optional[Dict[str, Any]] = None
    cost: Optional[Dict[str, float]] = None
    timeout: float = 120.0
    max_tokens: int = 4096


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load YAML file."""
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("PyYAML is required for config files: pip install pyyaml") from exc
    
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _load_toml(path: Path) -> Dict[str, Any]:
    """Load TOML file."""
    try:
        import tomllib
        _toml_load = tomllib.load
    except ImportError:
        try:
            import tomli  # type: ignore[import-not-found]
            _toml_load = tomli.load
        except ImportError as exc:
            raise RuntimeError("tomli is required for TOML config: pip install tomli") from exc
    
    with open(path, "rb") as f:
        return _toml_load(f)


def _parse_model_config(name: str, config: Dict[str, Any]) -> ModelConfig:
    """Parse a model configuration dict."""
    return ModelConfig(
        name=name,
        provider=config.get("provider", "openai-compatible"),
        model=config.get("model", name),
        base_url=config.get("base_url"),
        api_key=config.get("api_key"),
        prompt_format=config.get("prompt_format", "chat"),
        capabilities=config.get("capabilities"),
        cost=config.get("cost"),
        timeout=config.get("timeout", 120.0),
        max_tokens=config.get("max_tokens", 4096),
    )


def _create_provider(config: ModelConfig) -> ModelProvider:
    """Create a ModelProvider from configuration."""
    # Resolve prompt format
    prompt_format = PROMPT_FORMATS.get(config.prompt_format, CHAT_FORMAT)
    
    # Build capabilities
    caps = ModelCapabilities()
    if config.capabilities:
        caps = ModelCapabilities(
            json_mode=config.capabilities.get("json_mode", True),
            sql_specialist=config.capabilities.get("sql_specialist", False),
            reasoning=config.capabilities.get("reasoning", False),
            fast=config.capabilities.get("fast", False),
        )
    
    # Build cost
    cost = ModelCost()
    if config.cost:
        cost = ModelCost(
            input_cost_per_1k=config.cost.get("input_cost_per_1k", 0.0),
            output_cost_per_1k=config.cost.get("output_cost_per_1k", 0.0),
        )
    
    # Resolve API key from environment if not provided
    api_key = config.api_key
    if api_key is None:
        env_var = f"{config.provider.upper().replace('-', '_')}_API_KEY"
        api_key = os.environ.get(env_var)
        if config.provider == "openai-compatible":
            api_key = api_key or os.environ.get("OPENAI_API_KEY") or "unused"
    
    # Create the provider based on type
    if config.provider == "anthropic":
        from .llm_providers import create_anthropic_client
        client = create_anthropic_client(
            model=config.model,
            api_key=api_key,
            tracker=None,
            input_cost_per_1k=cost.input_cost_per_1k,
            output_cost_per_1k=cost.output_cost_per_1k,
        )
        return ModelProvider(
            model_id=f"anthropic:{config.model}",
            complete_fn=client.complete,
            capabilities=caps,
            cost=cost,
            prompt_format=prompt_format,
        )
    
    elif config.provider == "openai":
        from .llm_providers import create_openai_client
        client = create_openai_client(
            model=config.model,
            api_key=api_key,
            tracker=None,
            input_cost_per_1k=cost.input_cost_per_1k,
            output_cost_per_1k=cost.output_cost_per_1k,
        )
        return ModelProvider(
            model_id=f"openai:{config.model}",
            complete_fn=client.complete,
            capabilities=caps,
            cost=cost,
            prompt_format=prompt_format,
        )
    
    elif config.provider in ("openai-compatible", "vllm", "ollama"):
        if not config.base_url:
            if config.provider == "vllm":
                config.base_url = "http://localhost:8000/v1"
            elif config.provider == "ollama":
                config.base_url = "http://localhost:11434/v1"
            else:
                raise ValueError(f"base_url required for {config.provider}")
        
        from .llm_providers import create_openai_compatible_client
        client = create_openai_compatible_client(
            base_url=config.base_url,
            model=config.model,
            api_key=api_key,
            tracker=None,
            input_cost_per_1k=cost.input_cost_per_1k,
            output_cost_per_1k=cost.output_cost_per_1k,
            timeout=config.timeout,
            max_tokens=config.max_tokens,
        )
        host = config.base_url.replace("http://", "").replace("https://", "").split("/")[0]
        return ModelProvider(
            model_id=f"{config.model}@{host}",
            complete_fn=client.complete,
            capabilities=caps,
            cost=cost,
            prompt_format=prompt_format,
        )
    
    elif config.provider == "deepseek":
        from .llm_providers import create_deepseek_client
        client = create_deepseek_client(
            model=config.model,
            api_key=api_key,
            tracker=None,
            input_cost_per_1k=cost.input_cost_per_1k or 0.00014,
            output_cost_per_1k=cost.output_cost_per_1k or 0.00028,
        )
        return ModelProvider(
            model_id=f"deepseek:{config.model}",
            complete_fn=client.complete,
            capabilities=caps,
            cost=cost,
            prompt_format=prompt_format,
        )
    
    elif config.provider == "groq":
        from .llm_providers import create_groq_client
        client = create_groq_client(
            model=config.model,
            api_key=api_key,
            tracker=None,
            input_cost_per_1k=cost.input_cost_per_1k or 0.00059,
            output_cost_per_1k=cost.output_cost_per_1k or 0.00079,
        )
        return ModelProvider(
            model_id=f"groq:{config.model}",
            complete_fn=client.complete,
            capabilities=caps,
            cost=cost,
            prompt_format=prompt_format,
        )
    
    elif config.provider == "together":
        from .llm_providers import create_together_client
        client = create_together_client(
            model=config.model,
            api_key=api_key,
            tracker=None,
            input_cost_per_1k=cost.input_cost_per_1k,
            output_cost_per_1k=cost.output_cost_per_1k,
        )
        return ModelProvider(
            model_id=f"together:{config.model}",
            complete_fn=client.complete,
            capabilities=caps,
            cost=cost,
            prompt_format=prompt_format,
        )
    
    else:
        raise ValueError(f"Unknown provider: {config.provider}")


def load_model_config(path: str) -> ModelRegistry:
    """Load model configuration from YAML or TOML file.
    
    Args:
        path: Path to config file (.yaml, .yml, or .toml)
    
    Returns:
        Configured ModelRegistry
    
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config is invalid
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    # Load based on extension
    suffix = config_path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        data = _load_yaml(config_path)
    elif suffix == ".toml":
        data = _load_toml(config_path)
    else:
        raise ValueError(f"Unsupported config format: {suffix}")
    
    # Parse models section
    models_data = data.get("models", {})
    if not models_data:
        raise ValueError("Config must have 'models' section")
    
    model_configs: Dict[str, ModelConfig] = {}
    for name, config in models_data.items():
        model_configs[name] = _parse_model_config(name, config)
    
    # Create providers
    providers: Dict[str, ModelProvider] = {}
    for name, config in model_configs.items():
        try:
            providers[name] = _create_provider(config)
            logger.debug("Created provider: %s (%s)", name, config.provider)
        except Exception as exc:
            logger.warning("Failed to create provider %s: %s", name, exc)
            raise ValueError(f"Failed to create provider {name}: {exc}") from exc
    
    # Build registry
    registry = ModelRegistry()
    
    # Assign roles
    roles_data = data.get("roles", {})
    for role_name, model_name in roles_data.items():
        if role_name not in ROLE_MAP:
            logger.warning("Unknown role: %s", role_name)
            continue
        if model_name not in providers:
            raise ValueError(f"Role {role_name} references unknown model: {model_name}")
        
        role = ROLE_MAP[role_name]
        registry.register(role, providers[model_name])
        logger.debug("Registered %s -> %s", role_name, model_name)
    
    # Set default
    default_name = data.get("default")
    if default_name:
        if default_name not in providers:
            raise ValueError(f"Default references unknown model: {default_name}")
        registry.default = providers[default_name]
        # Also register as REASONER if not already set (for fallback)
        if registry.get(ModelRole.REASONER) is None:
            registry.register(ModelRole.REASONER, providers[default_name])
    
    return registry
