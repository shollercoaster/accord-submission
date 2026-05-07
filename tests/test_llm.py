import pytest

from nl2sql.llm import LLMClient
from nl2sql.llm_providers import (
    create_anthropic_client,
    create_mock_client,
    create_openai_client,
)


def test_llm_client_complete_json():
    client = LLMClient(complete_fn=lambda _prompt: '{"ok": true}')
    assert client.complete_json("hi")["ok"] is True


def test_create_mock_client():
    client = create_mock_client()
    with pytest.raises(RuntimeError):
        client.complete("hi")


def test_openai_client_requires_api_key():
    # When package is installed but no API key, should still create client
    # (will fail on first call, not on creation)
    try:
        client = create_openai_client("gpt-4o-mini", api_key="test-key", tracker=None, input_cost_per_1k=0, output_cost_per_1k=0)
        assert client is not None
    except ImportError:
        pytest.skip("openai package not installed")


def test_anthropic_client_requires_api_key():
    # When package is installed but no API key, should still create client
    try:
        client = create_anthropic_client("claude-3-5-sonnet", api_key="test-key", tracker=None, input_cost_per_1k=0, output_cost_per_1k=0)
        assert client is not None
    except ImportError:
        pytest.skip("anthropic package not installed")
