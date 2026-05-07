from __future__ import annotations

import asyncio
import itertools
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional, cast

from .llm import LLMClient
from .usage import UsageTracker

logger = logging.getLogger("nl2sql")


# Default pricing per 1K tokens (USD), keyed by model id prefix.
# Reference points (late 2024 / 2025):
#   gpt-4o:        $2.50 / 1M input, $10.00 / 1M output
#   gpt-4o-mini:   $0.15 / 1M input, $0.60  / 1M output
#   gpt-4-turbo:   $10.00 / 1M input, $30.00 / 1M output
#   o1-preview:    $15.00 / 1M input, $60.00 / 1M output
#   o1-mini:       $3.00  / 1M input, $12.00 / 1M output
#   claude-3-5-sonnet: $3.00 / 1M input, $15.00 / 1M output
#   claude-3-5-haiku:  $0.80 / 1M input, $4.00  / 1M output
#   claude-3-opus:     $15.00 / 1M input, $75.00 / 1M output
# Update these when provider pricing changes; values shown are per-1K.
MODEL_PRICING_USD_PER_1K: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4-turbo": (0.01, 0.03),
    "gpt-4": (0.03, 0.06),
    "gpt-3.5-turbo": (0.0005, 0.0015),
    "o1-preview": (0.015, 0.06),
    "o1-mini": (0.003, 0.012),
    # Anthropic
    "claude-3-5-sonnet": (0.003, 0.015),
    "claude-3-5-haiku": (0.0008, 0.004),
    "claude-3-opus": (0.015, 0.075),
    "claude-3-sonnet": (0.003, 0.015),
    "claude-3-haiku": (0.00025, 0.00125),
}


def lookup_model_pricing(model: str) -> tuple[float, float]:
    """Return (input_cost_per_1k, output_cost_per_1k) for a model id.

    Matches the longest known prefix in MODEL_PRICING_USD_PER_1K so dated
    variants like "gpt-4o-2024-08-06" resolve to the gpt-4o tier. Returns
    (0.0, 0.0) if no entry matches; callers should treat that as "pricing
    unknown" rather than "free".
    """
    if not model:
        return (0.0, 0.0)
    name = model.lower()
    best_key: Optional[str] = None
    for key in MODEL_PRICING_USD_PER_1K:
        if name.startswith(key) and (best_key is None or len(key) > len(best_key)):
            best_key = key
    if best_key is None:
        return (0.0, 0.0)
    return MODEL_PRICING_USD_PER_1K[best_key]


@dataclass(frozen=True)
class CacheConfig:
    enabled: bool
    cache_dir: str
    namespace: str
    batch_size: int


class _CacheSaverRunner:
    def __init__(self, cache: CacheConfig, api_key: Optional[str]) -> None:
        self._cache = cache
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._ready.wait()
        if api_key:
            os.environ.setdefault("OPENAI_API_KEY", api_key)
        self._request_cls: Optional[type] = None
        self._client = self._init_client()
        self._counter = itertools.count(1)
        self._lock = threading.Lock()

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    def _init_client(self):
        async def _build():
            from cachesaver.models.openai import AsyncOpenAI  # type: ignore[import-untyped]

            return AsyncOpenAI(
                namespace=self._cache.namespace,
                cachedir=self._cache.cache_dir,
                batch_size=self._cache.batch_size,
            )

        future = asyncio.run_coroutine_threadsafe(_build(), self._loop)
        client = future.result()
        if self._request_cls is None:
            from cachesaver.typedefs import Request  # type: ignore[import-untyped]

            self._request_cls = Request
        return client

    def _next_request_id(self) -> str:
        with self._lock:
            return str(next(self._counter))

    def request(self, model: str, messages: list[dict[str, str]]):
        if self._request_cls is None:
            raise RuntimeError("cache request class not initialized")
        request = self._request_cls(
            args=(),
            kwargs={"model": model, "messages": messages},
            n=1,
            request_id=self._next_request_id(),
            namespace=self._cache.namespace,
        )
        future = asyncio.run_coroutine_threadsafe(
            self._client.api.request(request), self._loop
        )
        return future.result()


_CACHESAVER_RUNNERS: dict[tuple[str, str, int], _CacheSaverRunner] = {}


def _get_cachesaver_runner(
    cache: CacheConfig, api_key: Optional[str]
) -> _CacheSaverRunner:
    key = (cache.cache_dir, cache.namespace, cache.batch_size)
    runner = _CACHESAVER_RUNNERS.get(key)
    if runner is None:
        runner = _CacheSaverRunner(cache, api_key)
        _CACHESAVER_RUNNERS[key] = runner
    return runner


def create_openai_client(
    model: str,
    api_key: Optional[str],
    tracker: Optional[UsageTracker],
    input_cost_per_1k: float,
    output_cost_per_1k: float,
    cache: Optional[CacheConfig] = None,
) -> LLMClient:
    if cache is not None and cache.enabled:
        try:
            import cachesaver  # type: ignore[import-untyped] # noqa: F401
        except ImportError:
            logger.warning("cachesaver package is not installed; cache disabled")
            cache = None
        if cache is None:
            pass
        else:
            runner = _get_cachesaver_runner(cache, api_key)

            def complete_cached(prompt: str) -> str:
                start = time.perf_counter()
                messages = [{"role": "user", "content": prompt}]
                resp = runner.request(model, messages)
                logger.debug(
                    "cachesaver request completed namespace=%s", cache.namespace
                )
                data = getattr(cast(Any, resp), "data", None) or []  # type: ignore[attr-defined]
                if tracker is not None:
                    usage = getattr(data[0], "usage", None) if data else None
                    if usage is not None:
                        tracker.record_tokens(
                            usage.prompt_tokens or 0,
                            usage.completion_tokens or 0,
                            input_cost_per_1k,
                            output_cost_per_1k,
                        )
                    else:
                        tracker.record_call()
                _ = time.perf_counter() - start
                if data:
                    choices = getattr(data[0], "choices", None) or []
                    message = getattr(choices[0], "message", None) if choices else None
                    content = getattr(message, "content", "") or ""
                else:
                    content = ""
                return content.strip()

            return LLMClient(
                complete_fn=complete_cached, name=f"openai:{model}", tracker=tracker
            )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is not installed") from exc

    client = OpenAI(api_key=api_key)

    def complete_live(prompt: str) -> str:
        start = time.perf_counter()
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        if tracker is not None:
            usage = getattr(resp, "usage", None)
            if usage is not None:
                tracker.record_tokens(
                    usage.prompt_tokens or 0,
                    usage.completion_tokens or 0,
                    input_cost_per_1k,
                    output_cost_per_1k,
                )
            else:
                tracker.record_call()
        _ = time.perf_counter() - start
        content = resp.choices[0].message.content or ""
        return content.strip()

    return LLMClient(complete_fn=complete_live, name=f"openai:{model}", tracker=tracker)


def create_anthropic_client(
    model: str,
    api_key: Optional[str],
    tracker: Optional[UsageTracker],
    input_cost_per_1k: float,
    output_cost_per_1k: float,
    max_tokens: int = 4096,
) -> LLMClient:
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError("anthropic package is not installed") from exc

    client = anthropic.Anthropic(api_key=api_key)

    def complete(prompt: str) -> str:
        start = time.perf_counter()
        resp = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        if tracker is not None:
            usage = getattr(resp, "usage", None)
            if usage is not None:
                tracker.record_tokens(
                    usage.input_tokens or 0,
                    usage.output_tokens or 0,
                    input_cost_per_1k,
                    output_cost_per_1k,
                )
            else:
                tracker.record_call()
        _ = time.perf_counter() - start
        text = ""
        for block in resp.content:
            if hasattr(block, "text"):
                text = cast(Any, block).text
                break

        return text.strip()

    return LLMClient(complete_fn=complete, name=f"anthropic:{model}", tracker=tracker)


def create_mock_client() -> LLMClient:
    def complete(_prompt: str) -> str:
        raise RuntimeError("mock client cannot complete prompts")

    return LLMClient(complete_fn=complete, name="mock")


# --- OpenAI-Compatible Providers ---
# These work with vLLM, Ollama, text-generation-inference, LocalAI, LiteLLM, etc.


def create_openai_compatible_client(
    base_url: str,
    model: str,
    api_key: Optional[str] = None,
    tracker: Optional[UsageTracker] = None,
    input_cost_per_1k: float = 0.0,
    output_cost_per_1k: float = 0.0,
    timeout: float = 120.0,
    max_tokens: int = 4096,
) -> LLMClient:
    """Create a client for any OpenAI-compatible API.

    Works with:
    - vLLM: base_url="http://localhost:8000/v1"
    - Ollama: base_url="http://localhost:11434/v1"
    - text-generation-inference: base_url="http://localhost:8080/v1"
    - LocalAI: base_url="http://localhost:8080/v1"
    - LiteLLM proxy: base_url="http://localhost:4000/v1"
    - Together.ai: base_url="https://api.together.xyz/v1"
    - Groq: base_url="https://api.groq.com/openai/v1"
    - DeepSeek: base_url="https://api.deepseek.com/v1"

    Args:
        base_url: Base URL of the OpenAI-compatible API (must include /v1)
        model: Model name/ID to use
        api_key: API key (use "unused" or any string for local servers)
        tracker: Optional usage tracker
        input_cost_per_1k: Cost per 1k input tokens
        output_cost_per_1k: Cost per 1k output tokens
        timeout: Request timeout in seconds
        max_tokens: Maximum tokens to generate

    Returns:
        LLMClient configured for the endpoint
    """
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is not installed") from exc

    # Many local servers don't need an API key, but the client requires one
    effective_api_key = api_key or os.environ.get("OPENAI_API_KEY") or "unused"

    client = OpenAI(
        base_url=base_url,
        api_key=effective_api_key,
        timeout=timeout,
    )

    def complete(prompt: str) -> str:
        start = time.perf_counter()
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        elapsed = time.perf_counter() - start

        if tracker is not None:
            usage = getattr(resp, "usage", None)
            if usage is not None:
                tracker.record_tokens(
                    usage.prompt_tokens or 0,
                    usage.completion_tokens or 0,
                    input_cost_per_1k,
                    output_cost_per_1k,
                )
            else:
                tracker.record_call()

        content = resp.choices[0].message.content
        if content is None:
            logger.warning(
                "empty response from %s/%s after %.2fs", base_url, model, elapsed
            )
            return ""

        logger.debug(
            "openai-compatible %s/%s completed in %.2fs", base_url, model, elapsed
        )
        return content.strip()

    # Create a readable name for logging
    host = base_url.replace("http://", "").replace("https://", "").split("/")[0]
    name = f"{model}@{host}"

    return LLMClient(complete_fn=complete, name=name, tracker=tracker)


def create_vllm_client(
    model: str,
    host: str = "localhost",
    port: int = 8000,
    **kwargs,
) -> LLMClient:
    """Create a client for vLLM server.

    Args:
        model: Model name loaded in vLLM
        host: vLLM server host
        port: vLLM server port (default 8000)
        **kwargs: Additional arguments passed to create_openai_compatible_client

    Returns:
        LLMClient configured for vLLM
    """
    return create_openai_compatible_client(
        base_url=f"http://{host}:{port}/v1",
        model=model,
        **kwargs,
    )


def create_ollama_client(
    model: str,
    host: str = "localhost",
    port: int = 11434,
    **kwargs,
) -> LLMClient:
    """Create a client for Ollama server.

    Args:
        model: Model name (e.g., "llama3", "codellama", "mistral")
        host: Ollama server host
        port: Ollama server port (default 11434)
        **kwargs: Additional arguments passed to create_openai_compatible_client

    Returns:
        LLMClient configured for Ollama
    """
    return create_openai_compatible_client(
        base_url=f"http://{host}:{port}/v1",
        model=model,
        **kwargs,
    )


def create_deepseek_client(
    model: str = "deepseek-chat",
    api_key: Optional[str] = None,
    tracker: Optional[UsageTracker] = None,
    # TODO: Costs are hardcoded and may become stale. Consider external config.
    input_cost_per_1k: float = 0.00014,  # $0.14/M input (as of 2024-12)
    output_cost_per_1k: float = 0.00028,  # $0.28/M output (as of 2024-12)
) -> LLMClient:
    """Create a client for DeepSeek API.

    Models:
    - deepseek-chat: General chat model
    - deepseek-coder: Code-focused model
    - deepseek-reasoner: R1 reasoning model

    Args:
        model: Model name
        api_key: DeepSeek API key (falls back to DEEPSEEK_API_KEY env var)
        tracker: Optional usage tracker
        input_cost_per_1k: Cost per 1k input tokens
        output_cost_per_1k: Cost per 1k output tokens

    Returns:
        LLMClient configured for DeepSeek
    """
    effective_api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not effective_api_key:
        raise ValueError(
            "DeepSeek API key required (set DEEPSEEK_API_KEY or pass api_key)"
        )

    return create_openai_compatible_client(
        base_url="https://api.deepseek.com/v1",
        model=model,
        api_key=effective_api_key,
        tracker=tracker,
        input_cost_per_1k=input_cost_per_1k,
        output_cost_per_1k=output_cost_per_1k,
    )


def create_together_client(
    model: str,
    api_key: Optional[str] = None,
    tracker: Optional[UsageTracker] = None,
    input_cost_per_1k: float = 0.0,
    output_cost_per_1k: float = 0.0,
) -> LLMClient:
    """Create a client for Together.ai API.

    Args:
        model: Model name (e.g., "meta-llama/Llama-3-70b-chat-hf")
        api_key: Together API key (falls back to TOGETHER_API_KEY env var)
        tracker: Optional usage tracker
        input_cost_per_1k: Cost per 1k input tokens
        output_cost_per_1k: Cost per 1k output tokens

    Returns:
        LLMClient configured for Together.ai
    """
    effective_api_key = api_key or os.environ.get("TOGETHER_API_KEY")
    if not effective_api_key:
        raise ValueError(
            "Together API key required (set TOGETHER_API_KEY or pass api_key)"
        )

    return create_openai_compatible_client(
        base_url="https://api.together.xyz/v1",
        model=model,
        api_key=effective_api_key,
        tracker=tracker,
        input_cost_per_1k=input_cost_per_1k,
        output_cost_per_1k=output_cost_per_1k,
    )


def create_groq_client(
    model: str = "llama-3.3-70b-versatile",
    api_key: Optional[str] = None,
    tracker: Optional[UsageTracker] = None,
    # TODO: Costs are hardcoded and may become stale. Consider external config.
    input_cost_per_1k: float = 0.00059,  # $0.59/M input (as of 2024-12)
    output_cost_per_1k: float = 0.00079,  # $0.79/M output (as of 2024-12)
) -> LLMClient:
    """Create a client for Groq API (fast inference).

    Args:
        model: Model name (e.g., "llama-3.3-70b-versatile", "mixtral-8x7b-32768")
        api_key: Groq API key (falls back to GROQ_API_KEY env var)
        tracker: Optional usage tracker
        input_cost_per_1k: Cost per 1k input tokens
        output_cost_per_1k: Cost per 1k output tokens

    Returns:
        LLMClient configured for Groq
    """
    effective_api_key = api_key or os.environ.get("GROQ_API_KEY")
    if not effective_api_key:
        raise ValueError("Groq API key required (set GROQ_API_KEY or pass api_key)")

    return create_openai_compatible_client(
        base_url="https://api.groq.com/openai/v1",
        model=model,
        api_key=effective_api_key,
        tracker=tracker,
        input_cost_per_1k=input_cost_per_1k,
        output_cost_per_1k=output_cost_per_1k,
    )


# --- Specialist SQL Model Providers ---
# These create ModelProvider directly (not LLMClient) for use with ModelRegistry


def create_xiyan_sql_provider(
    base_url: str,
    model: str = "XiYanSQL-QwenCoder-32B",
    api_key: Optional[str] = None,
    tracker: Optional[UsageTracker] = None,
    timeout: float = 120.0,
    max_tokens: int = 2048,
):
    """Create a ModelProvider for XiYanSQL specialist model.

    XiYanSQL is fine-tuned for text-to-SQL and outputs raw SQL.
    Uses instruction format prompts.

    Args:
        base_url: vLLM/Ollama server URL (e.g., http://localhost:8000/v1)
        model: Model name
        api_key: API key (optional for local servers)
        tracker: Optional usage tracker
        timeout: Request timeout
        max_tokens: Max tokens to generate

    Returns:
        ModelProvider configured for XiYanSQL
    """
    from .model_registry import ModelProvider, ModelCapabilities, ModelCost
    from .prompt_format import XIYAN_SQL_FORMAT

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is not installed") from exc

    effective_api_key = api_key or os.environ.get("OPENAI_API_KEY") or "unused"
    client = OpenAI(base_url=base_url, api_key=effective_api_key, timeout=timeout)

    def complete_fn(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content
        return content.strip() if content else ""

    host = base_url.replace("http://", "").replace("https://", "").split("/")[0]

    return ModelProvider(
        model_id=f"xiyan:{model}@{host}",
        complete_fn=complete_fn,
        capabilities=ModelCapabilities(
            json_mode=False,
            sql_specialist=True,
            reasoning=False,
            fast=False,
        ),
        cost=ModelCost(),  # Self-hosted, no API cost
        prompt_format=XIYAN_SQL_FORMAT,
        tracker=tracker,
    )


def create_omni_sql_provider(
    base_url: str,
    model: str = "OmniSQL-32B",
    api_key: Optional[str] = None,
    tracker: Optional[UsageTracker] = None,
    timeout: float = 120.0,
    max_tokens: int = 2048,
):
    """Create a ModelProvider for OmniSQL specialist model.

    OmniSQL is fine-tuned for text-to-SQL and outputs raw SQL.

    Args:
        base_url: vLLM/Ollama server URL
        model: Model name
        api_key: API key (optional for local servers)
        tracker: Optional usage tracker
        timeout: Request timeout
        max_tokens: Max tokens to generate

    Returns:
        ModelProvider configured for OmniSQL
    """
    from .model_registry import ModelProvider, ModelCapabilities, ModelCost
    from .prompt_format import OMNI_SQL_FORMAT

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is not installed") from exc

    effective_api_key = api_key or os.environ.get("OPENAI_API_KEY") or "unused"
    client = OpenAI(base_url=base_url, api_key=effective_api_key, timeout=timeout)

    def complete_fn(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content
        return content.strip() if content else ""

    host = base_url.replace("http://", "").replace("https://", "").split("/")[0]

    return ModelProvider(
        model_id=f"omni:{model}@{host}",
        complete_fn=complete_fn,
        capabilities=ModelCapabilities(
            json_mode=False,
            sql_specialist=True,
            reasoning=False,
            fast=False,
        ),
        cost=ModelCost(),
        prompt_format=OMNI_SQL_FORMAT,
        tracker=tracker,
    )
