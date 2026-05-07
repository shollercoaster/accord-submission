from nl2sql.cli import _build_llm
from nl2sql.usage import UsageTracker


class Args:
    provider = "none"
    model = ""
    input_cost_per_1k = 0.0
    output_cost_per_1k = 0.0


def test_build_llm_none():
    tracker = UsageTracker(cost_cap_usd=1.0, wall_time_cap_s=1)
    llm = _build_llm(Args(), tracker, provider="none", cache_cfg=None)
    assert llm is None
