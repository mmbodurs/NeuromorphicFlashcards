import json

import numpy as np
import pytest

from benchmark.__main__ import main
from benchmark.arena import _workload, evaluate
from benchmark.policies import DualTrace


def test_once_daily_study_uses_actual_elapsed_time_and_pre_review_probes():
    seen = []

    class EverySixHours:
        def __init__(self, cards):
            pass

        def update(self, ids, now, grades):
            seen.extend(now)
            return np.full(len(ids), 0.25)

    base = _workload(EverySixHours, 1, 3, 25)
    assert base["reviews"] == 12
    seen.clear()
    daily = _workload(EverySixHours, 1, 3, 25, sessions_per_day=1)
    assert seen == [0, 1, 2, 3]
    assert daily["reviews"] == 3
    assert daily["retention"] < base["retention"]
    assert daily["mean_delay_hours"] == 18


def test_rounded_intervals_distinguish_plan_from_realization():
    trial = _workload(DualTrace, 10, 1, 27, sessions_per_day=1)
    assert trial["intervals"]["minimum"] == 10
    assert trial["intervals"]["under_one_day"] == 0
    assert trial["mean_delay_hours"] == pytest.approx(20)


def test_lower_learning_gain_changes_outcomes_without_changing_initial_cards():
    default = evaluate(cards=15, days=5, events=10, seed=10)
    slower = evaluate(cards=15, days=5, events=10, seed=10, gain_scale=0.5)
    assert default[0]["retention"] > slower[0]["retention"]
    assert default[0]["log_loss"] != slower[0]["log_loss"]
    assert [p["cards"] for p in default[0]["profiles"]] == [p["cards"] for p in slower[0]["profiles"]]


def test_sessions_only_change_free_running_benchmark():
    original = evaluate(cards=8, events=5, days=3, seed=72)
    daily = evaluate(cards=8, events=5, days=3, seed=72, sessions_per_day=1)
    for base, actual in zip(original, daily):
        assert actual["rmse"] == base["rmse"]
        assert actual["log_loss"] == base["log_loss"]
        assert actual["reviews_per_card"] <= 3
    assert daily[0]["reviews"] < original[0]["reviews"]


@pytest.mark.parametrize("settings", [{"sessions_per_day": -1}, {"sessions_per_day": 1.5},
                                      {"gain_scale": 0}, {"gain_scale": np.inf}, {"gain_scale": np.nan}])
def test_invalid_study_conditions(settings):
    with pytest.raises(ValueError):
        evaluate(**settings)


def test_cli_records_conditions(capsys):
    main(["run", "--days", "4", "--events", "5", "--cards", "10", "--json",
          "--sessions-per-day", "2", "--gain-scale", "0.75"])
    report = json.loads(capsys.readouterr().out)
    assert report["settings"]["sessions_per_day"] == 2
    assert report["settings"]["gain_scale"] == 0.75
    assert all(0 <= row["mean_delay_hours"] < 12 for row in report["results"])
