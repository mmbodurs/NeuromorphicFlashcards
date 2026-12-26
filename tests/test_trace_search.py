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


@pytest.mark.parametrize("args,sessions,gain,intro", [
    (["--sessions-per-day", "1", "--gain-scale", "0.75", "--intro-days", "3"], 1, 0.75, 3),
    (["--sessions-per-day", "0"], 0, 1., 0),
    (["--gain-scale", "0.75"], 0, 0.75, 0),
])
def test_trace_single_condition_replays_each_seed(capsys, args, sessions, gain, intro):
    candidate = Candidate(20, 0.085, 0.5, 300, 0.55, 0.15, 0.4)
    main(["trace", "--cards", "20", "--days", "12", "--seeds", "3", "4",
          "--params", "20", "0.085", "0.5", "300", "0.55", "0.15", "0.4", *args])
    result = json.loads(capsys.readouterr().out)
    group, = result["conditions"]
    assert (group["sessions_per_day"], group["gain_scale"], group["intro_days"]) == (sessions, gain, intro)
    rows = [_workload(candidate.build, 20, 12, seed, sessions_per_day=sessions,
                      gain_scale=gain, intro_days=intro) for seed in (3, 4)]
    assert result["summary"]["runs"] == 2
    assert group["mean_reviews"] == pytest.approx(sum(r["reviews_per_card"] for r in rows) / 2)
    assert group["min_profile"] == min(p["retention"] for r in rows for p in r["profiles"])
    assert group["cards_below_target"] == sum(r["cards_below_target"] for r in rows)


@pytest.mark.parametrize("args", [
    ["--intro-days", "3"], ["--sessions-per-day", "2", "--intro-days", "1"],
    ["--sessions-per-day", "1", "--intro-days", "181"], ["--sessions-per-day", "-1"],
    ["--sessions-per-day", "1441"], ["--gain-scale", "0"], ["--gain-scale", "nan"],
])
def test_trace_rejects_invalid_study_conditions(args):
    with pytest.raises(SystemExit, match="2"):
        main(["trace", *args])
