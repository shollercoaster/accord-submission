"""Tests for adaptive N sampling and early consensus stop."""

from nl2sql.config import Config


class TestAdaptiveConfig:
    def test_defaults(self):
        cfg = Config()
        assert cfg.adaptive_sampling is True
        assert cfg.initial_candidates == 8
        assert cfg.consensus_threshold == 3

    def test_validation_initial_candidates(self):
        import pytest
        with pytest.raises(ValueError, match="initial_candidates"):
            Config(initial_candidates=0).validate()

    def test_validation_consensus_threshold(self):
        import pytest
        with pytest.raises(ValueError, match="consensus_threshold"):
            Config(consensus_threshold=0).validate()

    def test_max_repair_rounds_zero_ok(self):
        """max_repair_rounds=0 should be valid (disables repair)."""
        cfg = Config(max_repair_rounds=0)
        cfg.validate()  # Should not raise

    def test_max_repair_rounds_negative(self):
        import pytest
        with pytest.raises(ValueError, match="max_repair_rounds"):
            Config(max_repair_rounds=-1).validate()
