import numpy as np
import pytest

from benchmark.arena import Students, _workload, evaluate, reliability_bins, student_probability


def test_reliability_bins_keep_zero_one_and_empty_ranges():
    result = reliability_bins([0, 1, 0, 1], [0, 0.01, 0.5, 1])
    assert [r["count"] for r in result] == [2, 1, 1]
    assert [r["lower"] for r in result] == [0, 0.5, 0.9]
    assert result[0]["observed"] == 0.5
    assert result[0]["predicted"] == pytest.approx(0.005)
    assert result[-1]["predicted"] == 1


def test_profile_totals_and_reliability_recover_aggregate_results():
    rows = evaluate(cards=40, events=10, days=14, seed=10)
    for row in rows:
        profiles = row["profiles"]
        assert {p["profile"] for p in profiles} == {"Short", "Medium", "Long"}
        assert sum(p["cards"] for p in profiles) == 40
        assert sum(p["reviews"] for p in profiles) == row["reviews"]
        avg = sum(p["cards"] * p["retention"] for p in profiles) / 40
        assert avg == pytest.approx(row["retention"])
        prediction = row.get("calibration", row)
        if prediction["log_loss"] is not None:
            assert sum(b["count"] for b in prediction["test_bins"]) == row["test_events"]
            for p in profiles:
                assert 0 <= p["test_rmse"] <= 1
            mse = sum(p["cards"] * p["test_rmse"]**2 for p in profiles) / 40
            assert np.sqrt(mse) == pytest.approx(prediction["rmse"])


def test_single_card_has_one_populated_profile():
    results = evaluate(cards=1, events=5, days=1, seed=3)
    for row in results:
        assert len(row["profiles"]) == 1
        assert row["profiles"][0]["retention"] == pytest.approx(row["retention"])


def test_cards_below_target_use_individual_time_averages():
    class Deferred:
        def __init__(self, cards):
            pass

        def update(self, ids, now, grades):
            return np.full(len(ids), 10.)

    students = Students(100, 37)
    daily = [student_probability(day, students.half, students.lapse) for day in (1, 2)]
    missed = np.mean(daily, axis=0) < 0.9
    result = _workload(Deferred, 100, 2, 37)
    assert 0 < result["cards_below_target"] == missed.sum() < 100
    for group, (name, mask) in zip(result["profiles"], students.groups()):
        assert group["profile"] == name
        assert group["cards_below_target"] == missed[mask].sum()
