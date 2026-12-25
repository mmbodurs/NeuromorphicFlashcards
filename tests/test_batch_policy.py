import numpy as np
import pytest

from benchmark.policies import Legacy
from snn.scheduler import CardScheduler


def test_invalid_batch_grade_does_not_partially_apply():
    model = Legacy(2)
    with pytest.raises(ValueError):
        model.update(np.arange(2), np.zeros(2), [4, 5])
    ids, times, grades = np.arange(2), np.ones(2), [2, 3]
    np.testing.assert_array_equal(model.update(ids, times, grades), Legacy(2).update(ids, times, grades))


def test_batched_legacy_intervals_match_independent_scalar_cards():
    rng = np.random.default_rng(937)
    count = 50
    batch = Legacy(count)
    reference = [CardScheduler(t_last=0) for _ in range(count)]
    times = np.zeros(count)
    for _ in range(40):
        ids = rng.choice(count, size=17, replace=False)
        times[ids] += rng.choice([0, 1/6, 24., 10000.], len(ids))
        grades = rng.integers(1, 5, len(ids))
        expected = []
        for i, grade in zip(ids, grades):
            reference[i].review(int(grade), times[i]*86400)
            expected.append(reference[i].neuron.next_interval_hours()/24)
        np.testing.assert_allclose(batch.update(ids, times[ids], grades), expected, rtol=1e-14)
