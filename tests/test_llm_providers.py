"""Tests for llm_providers, especially OpenAI-compatible providers."""

import pytest
from unittest.mock import patch, MagicMock

from nl2sql.llm_providers import (
    MODEL_PRICING_USD_PER_1K,
    create_openai_compatible_client,
    create_vllm_client,
    create_ollama_client,
    create_deepseek_client,
    create_together_client,
    create_groq_client,
    create_mock_client,
    lookup_model_pricing,
)
from nl2sql.usage import UsageTracker

# OpenAI is imported locally in the function, so we patch openai.OpenAI
OPENAI_PATCH = "openai.OpenAI"


class TestCreateOpenAICompatibleClient:
    """Tests for create_openai_compatible_client."""
    
    def test_creates_client_with_base_url(self):
        """Should create client with custom base_url."""
        with patch(OPENAI_PATCH) as mock_openai:
            mock_instance = MagicMock()
            mock_openai.return_value = mock_instance
            
            # Clear env to test default "unused" key
            with patch.dict("os.environ", {}, clear=True):
                client = create_openai_compatible_client(
                    base_url="http://localhost:8000/v1",
                    model="my-model",
                )
            
            assert client.name == "my-model@localhost:8000"
            mock_openai.assert_called_once()
            call_kwargs = mock_openai.call_args[1]
            assert call_kwargs["base_url"] == "http://localhost:8000/v1"
            assert call_kwargs["api_key"] == "unused"  # Default when no key
    
    def test_uses_provided_api_key(self):
        """Should use provided API key."""
        with patch(OPENAI_PATCH) as mock_openai:
            mock_openai.return_value = MagicMock()
            
            create_openai_compatible_client(
                base_url="http://localhost:8000/v1",
                model="my-model",
                api_key="my-secret-key",
            )
            
            call_kwargs = mock_openai.call_args[1]
            assert call_kwargs["api_key"] == "my-secret-key"
    
    def test_complete_calls_api(self):
        """Should call the API and return content."""
        with patch(OPENAI_PATCH) as mock_openai:
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = "  Hello, world!  "
            mock_response.usage = None
            
            mock_instance = MagicMock()
            mock_instance.chat.completions.create.return_value = mock_response
            mock_openai.return_value = mock_instance
            
            client = create_openai_compatible_client(
                base_url="http://localhost:8000/v1",
                model="my-model",
            )
            
            result = client.complete("What is 2+2?")
            
            assert result == "Hello, world!"
            mock_instance.chat.completions.create.assert_called_once()
    
    def test_tracks_usage(self):
        """Should track token usage when tracker provided."""
        with patch(OPENAI_PATCH) as mock_openai:
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = "Response"
            mock_response.usage = MagicMock()
            mock_response.usage.prompt_tokens = 10
            mock_response.usage.completion_tokens = 5
            
            mock_instance = MagicMock()
            mock_instance.chat.completions.create.return_value = mock_response
            mock_openai.return_value = mock_instance
            
            tracker = UsageTracker(cost_cap_usd=10.0, wall_time_cap_s=60.0)
            client = create_openai_compatible_client(
                base_url="http://localhost:8000/v1",
                model="my-model",
                tracker=tracker,
                input_cost_per_1k=0.001,
                output_cost_per_1k=0.002,
            )
            
            client.complete("Test prompt")
            
            assert tracker.input_tokens == 10
            assert tracker.output_tokens == 5
    
    def test_handles_empty_response(self):
        """Should handle None content gracefully."""
        with patch(OPENAI_PATCH) as mock_openai:
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = None
            mock_response.usage = None
            
            mock_instance = MagicMock()
            mock_instance.chat.completions.create.return_value = mock_response
            mock_openai.return_value = mock_instance
            
            client = create_openai_compatible_client(
                base_url="http://localhost:8000/v1",
                model="my-model",
            )
            
            result = client.complete("Test")
            assert result == ""


class TestConvenienceWrappers:
    """Tests for convenience wrapper functions."""
    
    def test_vllm_client(self):
        """Should create vLLM client with correct URL."""
        with patch(OPENAI_PATCH) as mock_openai:
            mock_openai.return_value = MagicMock()
            
            create_vllm_client(model="my-model", host="gpu-server", port=8080)
            
            call_kwargs = mock_openai.call_args[1]
            assert call_kwargs["base_url"] == "http://gpu-server:8080/v1"
    
    def test_ollama_client(self):
        """Should create Ollama client with correct URL."""
        with patch(OPENAI_PATCH) as mock_openai:
            mock_openai.return_value = MagicMock()
            
            create_ollama_client(model="llama3")
            
            call_kwargs = mock_openai.call_args[1]
            assert call_kwargs["base_url"] == "http://localhost:11434/v1"
    
    def test_deepseek_requires_api_key(self):
        """Should raise if no API key for DeepSeek."""
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(ValueError, match="DeepSeek API key required"):
                create_deepseek_client()
    
    def test_deepseek_with_env_key(self):
        """Should use DEEPSEEK_API_KEY from environment."""
        with patch(OPENAI_PATCH) as mock_openai:
            mock_openai.return_value = MagicMock()
            
            with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}):
                create_deepseek_client()
            
            call_kwargs = mock_openai.call_args[1]
            assert call_kwargs["base_url"] == "https://api.deepseek.com/v1"
            assert call_kwargs["api_key"] == "test-key"
    
    def test_together_requires_api_key(self):
        """Should raise if no API key for Together."""
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(ValueError, match="Together API key required"):
                create_together_client(model="llama")
    
    def test_groq_requires_api_key(self):
        """Should raise if no API key for Groq."""
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(ValueError, match="Groq API key required"):
                create_groq_client()


class TestMockClient:
    """Tests for mock client."""

    def test_mock_client_raises(self):
        """Mock client should raise on complete."""
        client = create_mock_client()
        with pytest.raises(RuntimeError, match="mock client cannot complete"):
            client.complete("test")


class TestModelPricing:
    """Tests for the MODEL_PRICING_USD_PER_1K table and lookup."""

    def test_gpt_4o_pricing_present(self):
        """GPT-4o must be in the pricing table at the documented rate."""
        assert "gpt-4o" in MODEL_PRICING_USD_PER_1K
        in_cost, out_cost = MODEL_PRICING_USD_PER_1K["gpt-4o"]
        assert in_cost == 0.0025
        assert out_cost == 0.01

    def test_lookup_exact_match(self):
        assert lookup_model_pricing("gpt-4o") == (0.0025, 0.01)

    def test_lookup_dated_variant_uses_longest_prefix(self):
        # Dated variants like gpt-4o-2024-08-06 should resolve to gpt-4o,
        # not be confused with gpt-4 or gpt-4o-mini.
        assert lookup_model_pricing("gpt-4o-2024-08-06") == (0.0025, 0.01)
        assert lookup_model_pricing("gpt-4o-mini-2024-07-18") == (0.00015, 0.0006)

    def test_lookup_unknown_returns_zero(self):
        # Unknown model => (0.0, 0.0); caller decides how to handle.
        assert lookup_model_pricing("totally-made-up-model") == (0.0, 0.0)
        assert lookup_model_pricing("") == (0.0, 0.0)

    def test_lookup_is_case_insensitive(self):
        assert lookup_model_pricing("GPT-4o") == (0.0025, 0.01)
