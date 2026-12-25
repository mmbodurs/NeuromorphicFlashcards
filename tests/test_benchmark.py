import math

import numpy as np
import pytest
from fsrs import Card, Rating
from datetime import timedelta

from benchmark.arena import evaluate, scores, daily_sum, student_probability
from benchmark.policies import FSRS, SM2, EPOCH


def test_sm2_intervals_and_lapse():
    policy = SM2(1)
    ids = np.array([0])
    def review(grade):
        return policy.update(ids, np.zeros(1), np.array([grade]))[0]
    assert [review(3) for _ in range(3)] == [1, 6, 15]
    assert review(1) == 1
    assert review(3) == 1
    assert review(3) == 6
    assert review(3) < 15


def test_fsrs_matches_pinned_library_with_supplied_clock():
    model = FSRS(1)
    ids = np.array([0])
    card = Card(card_id=1, due=EPOCH)
    for day, grade in [(0, 3), (0.5, 2), (3, 1), (11, 4)]:
        now = EPOCH + timedelta(days=day)
        assert model.predict(ids, [day])[0] == pytest.approx(
            model.scheduler.get_card_retrievability(card, now))
        card, _ = model.scheduler.review_card(card, Rating(grade), now)
        assert model.update(ids, [day], [grade])[0] == pytest.approx(
            (card.due - now).total_seconds() / 86400)


def test_probability_metrics_clip_only_inside_log():
    loss, rmse = scores([1, 0], [0.75, 0.25])
    assert loss == pytest.approx(-math.log(0.75))
    assert rmse == pytest.approx(0.25)
    assert scores([1], [0])[1] == 1
    assert math.isfinite(scores([1], [0])[0])


def test_daily_probes_before_review_include_right_endpoint():
    for start, end in [(0, 4), (0.25, 4), (1, 1.5), (1.25, 4.75)]:
        expected = sum(student_probability(day-start, 3, 0.02)
                       for day in range(math.floor(start)+1, math.floor(end)+1))
        assert daily_sum(start, end, 3, 0.02) == pytest.approx(expected)


def test_replay_and_workload_reproducible():
    rows = evaluate(cards=12, events=10, days=12, seed=17)
    assert rows == evaluate(cards=12, events=10, days=12, seed=17)
    assert {r["model"] for r in rows} == {"Dual trace", "FSRS 6.3.0", "SM-2", "Legacy SNN"}
    for row in rows:
        assert row["test_events"] == 24
        assert row["validation_events"] == 24
        assert row["reviews_per_card"] == row["reviews"] / 12
        assert 0 < row["retention"] <= 1
        assert row["met_target"] == (row["retention"] >= 0.9)
        if row["model"] in {"SM-2", "Legacy SNN"}:
            assert row["log_loss"] is None and row["rmse"] is None
        else:
            assert row["log_loss"] >= 0 and 0 <= row["rmse"] <= 1


@pytest.mark.parametrize("kwargs", [{"cards": 0}, {"events": 4}, {"days": 0}, {"seed": -1}])
def test_invalid_shapes(kwargs):
    with pytest.raises(ValueError):
        evaluate(**kwargs)
