import numpy as np
import pytest

from benchmark.policies import AdaptiveTrace
from snn.dual_trace import advance, predict


def test_introduction_on_later_date_does_not_award_spacing():
    model = AdaptiveTrace(2)
    intervals = model.update([0, 1], [0., 100.], [3, 3])
    assert intervals[0] == intervals[1]
    assert model.slow_days[0] == model.slow_days[1]


def test_adaptive_trial_reports_parameters_and_meets_profile_target():
    from benchmark.arena import evaluate
    rows = evaluate(cards=400, events=5, days=180, seed=64, compare_traces=True)
    result = next(row for row in rows if row["model"] == AdaptiveTrace.name)
    assert result["parameters"]["growth"] == AdaptiveTrace.growth
    assert result["parameters"]["shrink"] == AdaptiveTrace.shrink
    assert result["parameters"]["ceiling_days"] == AdaptiveTrace.ceiling_days
    assert result["reviews_per_card"] < 50
    assert result["intervals"]["review_recall"] > 0.90
    assert all(group["retention"] >= 0.90 for group in result["profiles"])


def test_adaptation_uses_only_completed_spaced_events():
    policy = AdaptiveTrace(2)
    initial = policy.slow_days.copy()
    ids = np.arange(2)
    policy.update(ids, np.zeros(2), [3, 3])
    np.testing.assert_array_equal(initial, policy.slow_days)
    policy.update(ids, np.array([0., 1.]), [4, 2])
    assert policy.slow_days[0] == initial[0]
    assert policy.slow_days[1] > initial[1]
    preserved = policy.slow_days.copy()
    only_second = np.array([1])
    policy.predict(only_second, np.array([3.]))
    np.testing.assert_array_equal(preserved, policy.slow_days)
    policy.update(only_second, np.array([3.]), [1])
    assert policy.slow_days[0] == preserved[0]
    assert policy.slow_days[1] < preserved[1]


def test_decay_uses_previous_constant_then_plans_with_new_one():
    model = AdaptiveTrace(1)
    model.update([0], [0.], [3])
    old = model.slow_days[0]
    estimate = model.predict([0], [3.])
    expected = advance(model.fast[0], model.slow[0], model.voltage[0], 3., 3,
                       model.params, slow_days=old)
    assert estimate[0] == pytest.approx(expected.probability)
    interval = model.update([0], [3.], [3])
    assert model.slow[0] == pytest.approx(expected.slow)
    assert model.slow_days[0] > old
    assert model.params.min_days < interval[0] < model.params.max_days
    assert predict(expected.fast, expected.slow, interval[0], model.params,
                   slow_days=model.slow_days[0]) == pytest.approx(0.9)


def test_invalid_batch_is_atomic_and_does_not_change_future_behavior():
    policy = AdaptiveTrace(2)
    policy.update([0, 1], [1., 1.], [3, 3])
    before = [a.copy() for a in (policy.fast, policy.slow, policy.voltage, policy.last, policy.slow_days)]
    for times, grades in [([3., 0.], [4, 3]), ([3., 2.], [4, 5])]:
        with pytest.raises(ValueError):
            policy.update([0, 1], times, grades)
    np.testing.assert_array_equal(before, [policy.fast, policy.slow, policy.voltage,
                                           policy.last, policy.slow_days])


def test_long_streak_and_repeated_lapses_stay_bounded():
    model = AdaptiveTrace(2)
    for i in range(120):
        interval = model.update([0, 1], [i, i], [4, 1])
        assert np.all((interval >= model.params.min_days) & (interval <= model.params.max_days))
    assert model.slow_days[0] == model.ceiling_days
    assert model.slow_days[1] == model.params.tau_slow
