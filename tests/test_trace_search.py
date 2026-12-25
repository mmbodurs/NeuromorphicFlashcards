import pytest

from benchmark.trace_search import Candidate, conditions, assess, candidates, rank
from benchmark.policies import AdaptiveTrace
from benchmark.arena import _workload


def test_candidate_grid_is_deterministic_and_keeps_target():
    options = list(candidates())
    assert len(set(options)) == len(options)
    for option in options:
        model = option.build(1)
        assert model.params.target == 0.9
        assert model.params.min_days == 1/6
        assert model.params.max_days == 30
        assert model.params.tau_slow < model.ceiling_days
    assert list(candidates()) == options


def test_screening_reproduces_existing_adaptive_policy():
    original = Candidate(100, 0.06, 0.8, 300, 0.55, 0.2, 0.75)
    assert original.build(5).parameters() == AdaptiveTrace(5).parameters()
    assert _workload(original.build, 5, 30, 7) == _workload(AdaptiveTrace, 5, 30, 7)


def test_assessment_includes_the_worst_profile_in_every_condition():
    candidate = Candidate(60, 0.06, 0.6, 300, 0.55, 0.2, 0.75)
    result = assess(candidate, seeds=[23, 24], cards=25, days=10)
    rows = [_workload(candidate.build, 25, 10, seed, sessions_per_day=sessions, gain_scale=scale)
            for seed in (23, 24) for sessions, scale in conditions]
    assert result["min_profile"] == min(p["retention"] for r in rows for p in r["profiles"])
    assert result["mean_reviews"] == pytest.approx(sum(r["reviews_per_card"] for r in rows) / len(rows))
    assert result["min_retention"] == min(r["retention"] for r in rows)
    assert result["runs"] == len(rows)


def test_rank_prioritizes_feasible_settings_then_load():
    cheap = {"mean_reviews": 20, "min_profile": 0.899, "min_retention": 0.95}
    acceptable = dict(cheap, mean_reviews=50, min_profile=0.905)
    costly = dict(acceptable, mean_reviews=65, min_profile=0.91)
    assert rank(acceptable) < rank(costly) < rank(cheap)
