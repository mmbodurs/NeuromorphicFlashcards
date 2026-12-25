import numpy as np
import pytest

from benchmark.arena import _workload
from benchmark.policies import DualTrace
from snn.dual_trace import DEFAULT, Parameters, advance, predict, schedule


def test_perfect_recall_equilibrium_explains_short_intervals():
    model = DualTrace(1)
    now = np.zeros(1)
    for _ in range(150):
        days = model.update([0], now, [3])
        now += days
    assert days[0] == pytest.approx(0.7682, abs=1e-4)
    decayed = model.slow[0] * np.exp(-days[0] / DEFAULT.tau_slow)
    gain = DEFAULT.eta_slow * (1 - DEFAULT.target) * (1 - decayed)
    assert model.slow[0] - decayed == pytest.approx(gain, abs=1e-6)
    assert schedule(1, 1)[0] == pytest.approx(4.5532, abs=1e-4)


def test_parameterized_policy_matches_core_on_partial_batches():
    params = Parameters(tau_slow=120, alpha=0.25, eta_slow=0.7)
    policy = DualTrace(3, params)
    first = advance(0, 0, 0, 0, 3, params)
    expected = schedule(first.fast, first.slow, params)[0]
    np.testing.assert_allclose(policy.update([0, 2], np.zeros(2), [3, 3]), expected)
    np.testing.assert_allclose(policy.predict([2], [2]), predict(first.fast, first.slow, 2, params))
    assert policy.fast[1] == policy.slow[1] == 0


def test_audit_counts_only_reviews_inside_horizon():
    result = _workload(DualTrace, 20, 1, 40)
    audit = result["intervals"]
    assert audit["under_one_day"] == result["reviews"]
    assert 20 <= audit["minimum"] <= audit["under_one_day"]
    assert audit["minimum"] + audit["interior"] + audit["maximum"] == result["reviews"]
    assert 0 <= audit["after_lapse"] < result["reviews"]
    assert 0 <= audit["review_recall"] <= 1
    assert 0 <= audit["mean_forecast"] <= 1
