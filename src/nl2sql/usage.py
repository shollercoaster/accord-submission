from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class UsageTracker:
    cost_cap_usd: float
    wall_time_cap_s: int
    start_time: float = field(default_factory=time.monotonic)
    total_cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    call_count: int = 0

    def record_tokens(self, input_tokens: int, output_tokens: int, input_cost_per_1k: float, output_cost_per_1k: float) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.call_count += 1
        cost = (input_tokens / 1000.0) * input_cost_per_1k + (output_tokens / 1000.0) * output_cost_per_1k
        self.total_cost_usd += cost
        self._check_budget()

    def record_call(self) -> None:
        self.call_count += 1
        self._check_budget()

    def check(self) -> None:
        self._check_budget()

    def elapsed_s(self) -> float:
        return time.monotonic() - self.start_time

    def _check_budget(self) -> None:
        if self.total_cost_usd > self.cost_cap_usd:
            raise RuntimeError("cost cap exceeded")
        if self.elapsed_s() > self.wall_time_cap_s:
            raise RuntimeError("wall time cap exceeded")
