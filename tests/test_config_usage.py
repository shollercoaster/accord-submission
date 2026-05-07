import pytest

from nl2sql.config import Config
from nl2sql.usage import UsageTracker


def test_config_validate_ok():
    cfg = Config()
    cfg.validate()


def test_config_validate_errors():
    cfg = Config(cost_cap_usd=-1)
    with pytest.raises(ValueError):
        cfg.validate()


def test_usage_tracker_cost_cap():
    tracker = UsageTracker(cost_cap_usd=0.01, wall_time_cap_s=10)
    with pytest.raises(RuntimeError):
        tracker.record_tokens(1000, 1000, 0.01, 0.01)
