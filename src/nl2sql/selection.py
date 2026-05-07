from __future__ import annotations

from collections import defaultdict
from typing import Iterable, List

from .config import Config
from .contracts import Candidate
from .tools.exec import fingerprint_result


def rank_candidates(candidates: Iterable[Candidate], cfg: Config) -> Candidate:
    """Rank candidates using cluster-first execution voting.

    Algorithm:
    1. Group exec_ok candidates by fingerprint_result (execution output).
    2. Pick the largest cluster (majority vote on execution output).
    3. Within that cluster, pick the candidate with the highest alignment_score.
    4. If no exec_ok candidates, fall back to best by alignment_score alone.
    """
    cfg.validate()
    all_candidates: List[Candidate] = list(candidates)
    if not all_candidates:
        raise ValueError("no candidates to rank")

    # Separate exec_ok vs non-exec_ok
    clusters: dict[str, List[Candidate]] = defaultdict(list)
    non_exec: List[Candidate] = []

    for c in all_candidates:
        if c.exec_result is not None and c.exec_result.status == "ok":
            fp = fingerprint_result(c.exec_result.columns, c.exec_result.sample_rows)
            clusters[fp].append(c)
        else:
            non_exec.append(c)

    if clusters:
        # Within the cluster, pick best by alignment_score
        def _alignment(c: Candidate) -> float:
            if c.verifier is not None:
                return c.verifier.alignment_score
            return c.score

        def _cluster_key(cluster: List[Candidate]) -> tuple[int, float]:
            return (len(cluster), max(_alignment(c) for c in cluster))

        # Pick the largest cluster (majority vote). For ties, prefer the
        # cluster whose best candidate has the strongest verifier alignment.
        largest_cluster = max(clusters.values(), key=_cluster_key)
        cluster_size = len(largest_cluster)

        best = max(largest_cluster, key=_alignment)
        # Boost score by cluster proportion
        total_exec = sum(len(v) for v in clusters.values())
        cluster_bonus = cluster_size / total_exec if total_exec > 0 else 0.0
        best.score = min(_alignment(best) + cluster_bonus * 0.1, 1.0)
        return best

    # No exec_ok candidates — fall back to best alignment_score
    def _score(c: Candidate) -> float:
        if c.verifier is not None:
            return max(c.score, c.verifier.alignment_score)
        return c.score

    best = max(all_candidates, key=_score)
    best.score = min(_score(best), 1.0)
    return best
