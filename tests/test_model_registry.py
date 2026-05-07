"""Tests for model_registry module."""

import threading
import pytest
from unittest.mock import MagicMock

from nl2sql.model_registry import (
    ModelRole,
    ModelCapabilities,
    ModelProvider,
    ModelRegistry,
)


class TestModelProvider:
    """Tests for ModelProvider."""
    
    def test_complete(self):
        """Should call complete_fn."""
        provider = ModelProvider(
            model_id="test",
            complete_fn=lambda p: f"response to: {p}",
        )
        assert provider.complete("hello") == "response to: hello"
    
    def test_complete_with_system_native(self):
        """Should use native system prompt handler if available."""
        provider = ModelProvider(
            model_id="test",
            complete_fn=lambda p: "unused",
            complete_with_system_fn=lambda s, u: f"sys={s}, user={u}",
        )
        result = provider.complete_with_system("be helpful", "what is 2+2?")
        assert result == "sys=be helpful, user=what is 2+2?"
    
    def test_complete_with_system_fallback(self):
        """Should concatenate system+user when no native support."""
        provider = ModelProvider(
            model_id="test",
            complete_fn=lambda p: f"got: {p}",
        )
        result = provider.complete_with_system("be helpful", "what is 2+2?")
        assert "be helpful" in result
        assert "what is 2+2?" in result
    
    def test_complete_json_native(self):
        """Should parse JSON response directly."""
        provider = ModelProvider(
            model_id="test",
            complete_fn=lambda p: '{"answer": 42}',
            capabilities=ModelCapabilities(json_mode=True),
        )
        assert provider.complete_json("test") == {"answer": 42}
    
    def test_complete_json_fuzzy_fallback(self):
        """Should use fuzzy extraction when native fails."""
        provider = ModelProvider(
            model_id="test",
            complete_fn=lambda p: 'Here is the answer:\n```json\n{"answer": 42}\n```',
            capabilities=ModelCapabilities(json_mode=True),
        )
        assert provider.complete_json("test") == {"answer": 42}
    
    def test_complete_json_no_json_mode(self):
        """Should use fuzzy extraction when json_mode=False."""
        provider = ModelProvider(
            model_id="test",
            complete_fn=lambda p: '{"answer": 42}',
            capabilities=ModelCapabilities(json_mode=False),
        )
        assert provider.complete_json("test") == {"answer": 42}
    
    def test_thread_safety(self):
        """Should be thread-safe."""
        call_count = {"n": 0}
        lock = threading.Lock()
        
        def slow_complete(prompt):
            with lock:
                call_count["n"] += 1
            return "done"
        
        provider = ModelProvider(model_id="test", complete_fn=slow_complete)
        
        threads = [
            threading.Thread(target=lambda: provider.complete("test"))
            for _ in range(10)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert call_count["n"] == 10


class TestModelRegistry:
    """Tests for ModelRegistry."""
    
    def make_provider(self, model_id: str) -> ModelProvider:
        return ModelProvider(
            model_id=model_id,
            complete_fn=lambda p: f"{model_id}: {p}",
        )
    
    def test_register_and_get(self):
        """Should register and retrieve providers."""
        registry = ModelRegistry()
        provider = self.make_provider("test")
        
        registry.register(ModelRole.REASONER, provider)
        
        assert registry.get(ModelRole.REASONER) == provider
        assert registry.get(ModelRole.SQL_GENERATOR) is None
    
    def test_require_found(self):
        """Should return provider when found."""
        registry = ModelRegistry()
        provider = self.make_provider("test")
        registry.register(ModelRole.REASONER, provider)
        
        assert registry.require(ModelRole.REASONER) == provider
    
    def test_require_not_found(self):
        """Should raise when provider not found."""
        registry = ModelRegistry()
        
        with pytest.raises(ValueError, match="No provider registered"):
            registry.require(ModelRole.REASONER)
    
    def test_fallback_to_reasoner(self):
        """Should fallback to REASONER when role not found."""
        registry = ModelRegistry()
        reasoner = self.make_provider("reasoner")
        registry.register(ModelRole.REASONER, reasoner)
        
        # SQL_GENERATOR not registered, should fallback to REASONER
        result = registry.get_with_fallback(ModelRole.SQL_GENERATOR)
        assert result == reasoner
    
    def test_fallback_to_default(self):
        """Should fallback to default when REASONER not available."""
        default = self.make_provider("default")
        registry = ModelRegistry(default=default)
        
        result = registry.get_with_fallback(ModelRole.SQL_GENERATOR)
        assert result == default
    
    def test_fallback_chain_priority(self):
        """Fallback priority: exact role > REASONER > default."""
        registry = ModelRegistry()
        exact = self.make_provider("exact")
        reasoner = self.make_provider("reasoner")
        default = self.make_provider("default")
        
        registry.default = default
        registry.register(ModelRole.REASONER, reasoner)
        registry.register(ModelRole.SQL_GENERATOR, exact)
        
        # Exact match
        assert registry.get_with_fallback(ModelRole.SQL_GENERATOR) == exact
        # Fallback to REASONER
        assert registry.get_with_fallback(ModelRole.VERIFIER) == reasoner
    
    def test_fallback_no_provider(self):
        """Should raise when no fallback available."""
        registry = ModelRegistry()
        
        with pytest.raises(ValueError, match="no fallback available"):
            registry.get_with_fallback(ModelRole.SQL_GENERATOR)
    
    def test_from_llm_client(self):
        """Should wrap LLMClient for backward compatibility."""
        mock_llm = MagicMock()
        mock_llm.name = "gpt-4"
        mock_llm.complete = lambda p: "response"
        mock_llm.tracker = None
        
        registry = ModelRegistry.from_llm_client(mock_llm)
        
        # Should have default and REASONER
        assert registry.default is not None
        assert registry.get(ModelRole.REASONER) is not None
        
        # Should be able to get any role via fallback
        provider = registry.get_with_fallback(ModelRole.SQL_GENERATOR)
        assert provider.model_id == "gpt-4"
    
    def test_single_model(self):
        """Should register provider for all roles."""
        provider = self.make_provider("universal")
        registry = ModelRegistry.single_model(provider)
        
        for role in ModelRole:
            assert registry.get(role) == provider
        assert registry.default == provider
