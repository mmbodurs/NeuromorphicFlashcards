import numpy as np
import pytest

from benchmark.arena import Students, _workload, student_probability


class FixedIntervals:
    """Three schedules exercise same-day, exact-day, and multi-day review times."""

    def __init__(self, cards):
        self.intervals = np.array([0.25, 1., 3.5])[:cards]

    def update(self, ids, now, grades):
        return self.intervals[ids]


@pytest.mark.parametrize("days", [1, 7])
def test_event_driven_totals_match_quarter_day_simulation(days):
    cards, seed = 3, 201
    policy = FixedIntervals(cards)
    students = Students(cards, seed)
    # A given card sees the same uniform draw at its nth exposure in both
    # simulations, even as the three schedules diverge in calendar time.
    rng = np.random.default_rng([seed, 2])
    draws = rng.random((4 * days, 2, cards))
    due = policy.intervals.copy()
    count = np.zeros(cards, dtype=int)
    probes = []
    for tick in range(1, 4*days+1):
        now = tick/4
        if tick % 4 == 0:
            probes.append(student_probability(now-students.last, students.half, students.lapse))
        for i in np.flatnonzero(due == now):
            draw, quality = draws[count[i], :, i]
            students.review([i], np.array([now]), np.array([draw]), np.array([quality]))
            count[i] += 1
            due[i] += policy.intervals[i]

    result = _workload(FixedIntervals, cards, days, seed)
    assert result["reviews"] == count.sum()
    assert result["retention"] == pytest.approx(np.mean(probes))
