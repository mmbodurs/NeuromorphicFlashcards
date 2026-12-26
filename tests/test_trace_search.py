import json

import pytest

from benchmark.trace_search import Candidate, conditions, assess, candidates, rank
from benchmark.policies import AdaptiveTrace
from benchmark.arena import _workload
from benchmark.__main__ import main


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


def test_candidate_cli_returns_all_conditions_and_reproducible_summary(capsys):
    args = ["trace", "--cards", "15", "--days", "8", "--seeds", "71", "72",
            "--params", "40", "0.06", "0.5", "300", "0.55", "0.2", "0.75"]
    main(args)
    report = json.loads(capsys.readouterr().out)
    assert report["seeds"] == [71, 72]
    assert report["parameters"]["tau_slow"] == 40
    assert report["parameters"]["target"] == 0.9
    assert len(report["conditions"]) == len(conditions)
    assert report["summary"]["runs"] == len(conditions) * 2
    for condition in report["conditions"]:
        assert condition["min_profile"] <= condition["min_retention"]
        assert condition["profiles"]["Short"]["reviews_per_card"] >= 0
        assert sum(p["cards_below_target"] for p in condition["profiles"].values()) == condition["cards_below_target"]
        assert 0 <= condition["cards_below_target"] <= 30
        assert condition["mean_reviews"] >= 0
    main(args)
    assert json.loads(capsys.readouterr().out) == report


@pytest.mark.parametrize("extra", [["--seeds", "4", "4"], ["--seeds", "-1"],
                                    ["--days", "0"], ["--cards", "0"],
                                    ["--params", "1", ".5", ".8", "50", ".4", ".2", ".8"]])
def test_invalid_trace_arguments_are_cli_errors(extra):
    with pytest.raises(SystemExit, match="2"):
        main(["trace", *extra])
