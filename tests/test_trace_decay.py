from dataclasses import replace

import numpy as np
import pytest

from snn.dual_trace import DEFAULT, predict, advance, schedule


def test_independent_slow_decay_matches_scalar_parameters():
    tau = np.array([30, 120, 480, 1500])
    fast = np.array([0.9, 0.5, 0.35, 0.1])
    slow = np.array([0.3, 0.6, 0.9, 1.0])
    days, reasons = schedule(fast, slow, slow_days=tau)
    grades = np.arange(1, 5)
    result = advance(fast, slow, 0.5, days, grades, slow_days=tau)
    probability = predict(fast, slow, days, slow_days=tau)
    for i, value in enumerate(tau):
        p = replace(DEFAULT, tau_slow=value)
        expected_days, reason = schedule(fast[i], slow[i], p)
        assert days[i] == pytest.approx(expected_days, abs=1e-8)
        assert reasons[i] == reason
        scalar = advance(fast[i], slow[i], 0.5, days[i], grades[i], p)
        assert probability[i] == pytest.approx(scalar.probability)
        np.testing.assert_allclose([field[i] for field in result], scalar)


def test_single_state_can_compare_multiple_time_constants():
    tau = np.array([30, 60, 90])
    days, _ = schedule(0.9, 0.8, slow_days=tau)
    assert days.shape == tau.shape
    assert np.all(np.diff(days) > 0)
    np.testing.assert_allclose(predict(0.9, 0.8, days, slow_days=tau), 0.9)


@pytest.mark.parametrize("value", [np.nan, np.inf, -1, 0, DEFAULT.tau_fast])
def test_reject_invalid_slow_times_in_any_lane(value):
    bad = np.array([45, value])
    with pytest.raises(ValueError):
        predict(1, 1, 3, slow_days=bad)
    with pytest.raises(ValueError):
        schedule(1, 1, slow_days=bad)
    with pytest.raises(ValueError):
        advance(1, 1, 0, 2, 4, slow_days=bad)
