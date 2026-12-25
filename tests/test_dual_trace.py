from dataclasses import replace
import math

import numpy as np
import pytest

from snn.dual_trace import Parameters, advance, predict, schedule


def test_review_uses_decayed_traces_before_observing_outcome():
    f, s, v, d = 0.8, 0.6, 0.2, 1
    fast, slow = f / math.e, s * math.exp(-1 / 30)
    drive = 0.4 * fast + 0.6 * slow
    p = 1 / (1 + math.exp(-10 * (drive - 0.3)))
    outcome = advance(f, s, v, d, 3)
    assert outcome.probability == pytest.approx(p)
    assert outcome.fast == pytest.approx(fast + 0.9 * (1 - fast))
    assert outcome.slow == pytest.approx(slow + 0.35 * (1 - p) * (1 - slow))
    assert outcome.voltage == pytest.approx(v / math.e + drive)
    assert not outcome.fired
    loss = advance(f, s, v, d, 1)
    assert loss.probability == outcome.probability
    assert loss.fast == 0 and loss.slow == pytest.approx(0.5 * slow)


def test_threshold_reset_and_consolidation_at_equal_slow_weight():
    full = advance(1, 1, 0, 0, 4)
    assert full.fired and full.voltage == 0 and full.peak == 1
    assert advance(0, 0.5, 0, 0, 2).slow > advance(1, 0.5, 0, 0, 2).slow
    assert predict(0.8, 0.6, 10000) < predict(0.8, 0.6, 1) < predict(0.8, 0.6, 0)


def test_schedule_bounds_root_and_no_mutation():
    f = np.array([0., 1., 1.])
    s = np.array([0., 1., 0.5])
    days, reason = schedule(f, s)
    assert reason.tolist() == ["minimum", "target", "target"]
    assert days[0] == pytest.approx(1 / 6)
    np.testing.assert_allclose(predict(f[1:], s[1:], days[1:]), 0.9, atol=1e-9)
    assert schedule(1, 1, Parameters(max_days=0.5)) == (0.5, "maximum")
    np.testing.assert_array_equal(f, [0, 1, 1])


@pytest.mark.parametrize("args", [
    (-0.1, 0, 0, 0, 1), (0, 1.1, 0, 0, 2), (0, 0, np.nan, 0, 3),
    (0, 0, 0, -1, 4), (0, 0, 0, np.inf, 4), (0, 0, 0, 0, 5),
    (0, 0, 0, 0, 2.5), (0, 0, 0, 0, True),
])
def test_bad_events(args):
    with pytest.raises(ValueError):
        advance(*args)


@pytest.mark.parametrize("changes", [
    {"tau_slow": 1}, {"tau_fast": 0}, {"alpha": -1}, {"gain": np.inf},
    {"threshold": 2}, {"eta_slow": 0}, {"eta_fast": 2}, {"retained": 1},
    {"target": 0}, {"min_days": 0}, {"max_days": 0.1}, {"tau_mem": 0},
])
def test_bad_parameters(changes):
    with pytest.raises(ValueError):
        replace(Parameters(), **changes)


def test_10000_independent_sequences_of_twenty_events():
    rng = np.random.default_rng(421)
    f = s = v = np.zeros(10000)
    for _ in range(20):
        result = advance(f, s, v, rng.choice([0, 0.5, 3, 10000], len(f)),
                         rng.integers(1, 5, len(f)))
        f, s, v = result.fast, result.slow, result.voltage
        for values in (f, s, v, result.probability):
            assert np.all((values >= 0) & (values <= 1))
        days, _ = schedule(f, s)
        assert np.all((days >= 1/6) & (days <= 30))
