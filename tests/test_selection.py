from nl2sql.config import Config
from nl2sql.contracts import Candidate, ExecResult, VerifierReport
from nl2sql.selection import rank_candidates


def _exec_ok(columns=None, rows=None):
    return ExecResult(
        status="ok",
        row_count=1,
        columns=columns or ["a"],
        sample_rows=rows or [["1"]],
    )


def _verifier(score: float):
    return VerifierReport(alignment_score=score)


class TestClusterVoting:
    def test_majority_cluster_wins(self):
        """Largest cluster of same-result candidates wins."""
        exec_a = _exec_ok(["x"], [["1"]])
        exec_b = _exec_ok(["y"], [["2"]])
        candidates = [
            Candidate(candidate_id="c1", sql="select x", exec_result=exec_a, verifier=_verifier(0.8)),
            Candidate(candidate_id="c2", sql="select x2", exec_result=exec_a, verifier=_verifier(0.7)),
            Candidate(candidate_id="c3", sql="select y", exec_result=exec_b, verifier=_verifier(0.9)),
        ]
        best = rank_candidates(candidates, Config())
        # c1 and c2 form the majority cluster; c1 has higher alignment
        assert best.candidate_id == "c1"

    def test_tie_breaking_by_alignment(self):
        """Within same-size clusters, pick by alignment score."""
        exec_a = _exec_ok(["x"], [["1"]])
        candidates = [
            Candidate(candidate_id="c1", sql="s1", exec_result=exec_a, verifier=_verifier(0.6)),
            Candidate(candidate_id="c2", sql="s2", exec_result=exec_a, verifier=_verifier(0.9)),
        ]
        best = rank_candidates(candidates, Config())
        assert best.candidate_id == "c2"

    def test_equal_size_clusters_pick_best_alignment(self):
        """When clusters tie in size, prefer the cluster with the best alignment."""
        exec_a = _exec_ok(["x"], [["1"]])
        exec_b = _exec_ok(["y"], [["2"]])
        candidates = [
            Candidate(candidate_id="c1", sql="s1", exec_result=exec_a, verifier=_verifier(0.2)),
            Candidate(candidate_id="c2", sql="s2", exec_result=exec_b, verifier=_verifier(0.9)),
        ]
        best = rank_candidates(candidates, Config())
        assert best.candidate_id == "c2"

    def test_no_exec_ok_fallback(self):
        """When no candidate executed successfully, fall back to alignment."""
        exec_err = ExecResult(status="error", error="syntax error")
        candidates = [
            Candidate(candidate_id="c1", sql="s1", exec_result=exec_err, verifier=_verifier(0.3)),
            Candidate(candidate_id="c2", sql="s2", exec_result=exec_err, verifier=_verifier(0.7)),
        ]
        best = rank_candidates(candidates, Config())
        assert best.candidate_id == "c2"

    def test_empty_raises(self):
        """Empty candidates should raise ValueError."""
        import pytest
        with pytest.raises(ValueError, match="no candidates"):
            rank_candidates([], Config())

    def test_single_candidate(self):
        """Single candidate is returned as-is."""
        c = Candidate(candidate_id="c1", sql="s1", exec_result=_exec_ok(), verifier=_verifier(0.5))
        best = rank_candidates([c], Config())
        assert best.candidate_id == "c1"

    def test_score_capped_at_one(self):
        """Score should never exceed 1.0."""
        exec_a = _exec_ok()
        candidates = [
            Candidate(candidate_id="c1", sql="s1", exec_result=exec_a, verifier=_verifier(1.0)),
        ]
        best = rank_candidates(candidates, Config())
        assert best.score <= 1.0
