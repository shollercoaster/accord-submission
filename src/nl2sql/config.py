from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class ScaleMode:
    cost_cap_usd: float = 3.0
    wall_time_cap_s: int = 120
    max_candidates: int = 24


@dataclass
class Config:
    cost_cap_usd: float = 1.0
    wall_time_cap_s: int = 60
    input_cost_per_1k: float = 0.0
    output_cost_per_1k: float = 0.0
    max_candidates: int = 24
    max_rounds: int = 2
    exec_timeout_s: int = 20
    sample_limit: int = 200
    early_stop_confidence: float = 0.85
    candidate_parallelism: int = 4
    enable_interaction: bool = True
    dialects: Tuple[str, ...] = ("sqlite", "duckdb")
    max_repair_rounds: int = 2
    adaptive_sampling: bool = True
    initial_candidates: int = 8
    consensus_threshold: int = 3
    # Alignment threshold for triggering repair on executable-but-likely-wrong
    # candidates. When the chosen candidate's verifier alignment_score is
    # strictly below this value, repair is engaged with the verifier's concerns
    # and a competing cluster's SQL (when available). Set to 0.0 to disable
    # the low-alignment trigger entirely (exec-fail trigger still fires).
    repair_alignment_threshold: float = 0.7
    scale_mode: ScaleMode = field(default_factory=ScaleMode)

    def validate(self) -> None:
        if self.cost_cap_usd <= 0:
            raise ValueError("cost_cap_usd must be positive")
        if self.wall_time_cap_s <= 0:
            raise ValueError("wall_time_cap_s must be positive")
        if self.max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
        if self.max_rounds <= 0:
            raise ValueError("max_rounds must be positive")
        if self.exec_timeout_s <= 0:
            raise ValueError("exec_timeout_s must be positive")
        if self.sample_limit <= 0:
            raise ValueError("sample_limit must be positive")
        if not 0 < self.early_stop_confidence <= 1:
            raise ValueError("early_stop_confidence must be in (0, 1]")
        if self.candidate_parallelism <= 0:
            raise ValueError("candidate_parallelism must be positive")
        if self.input_cost_per_1k < 0:
            raise ValueError("input_cost_per_1k must be non-negative")
        if self.output_cost_per_1k < 0:
            raise ValueError("output_cost_per_1k must be non-negative")
        if self.max_repair_rounds < 0:
            raise ValueError("max_repair_rounds must be non-negative")
        if self.initial_candidates <= 0:
            raise ValueError("initial_candidates must be positive")
        if self.consensus_threshold <= 0:
            raise ValueError("consensus_threshold must be positive")
        if not 0.0 <= self.repair_alignment_threshold <= 1.0:
            raise ValueError("repair_alignment_threshold must be in [0, 1]")
        if self.scale_mode.cost_cap_usd <= 0:
            raise ValueError("scale_mode.cost_cap_usd must be positive")
        if self.scale_mode.wall_time_cap_s <= 0:
            raise ValueError("scale_mode.wall_time_cap_s must be positive")
        if self.scale_mode.max_candidates <= 0:
            raise ValueError("scale_mode.max_candidates must be positive")
