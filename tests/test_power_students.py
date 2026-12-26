import json

import numpy as np
import pytest

from benchmark.__main__ import main
from benchmark.arena import PowerStudents, Students, evaluate, history
from benchmark.policies import FSRS, ScreenedTrace


def test_same_learners_half_lives_and_different_tail():
    exp, power = Students(60, 72), PowerStudents(60, 72)
    for field in ("initial", "gain", "group", "lapse"):
        np.testing.assert_array_equal(getattr(exp, field), getattr(power, field))
    np.testing.assert_allclose(power.probability(power.half, power.half, power.lapse),
                               (1-power.lapse)/2)
    assert power.probability(20, 5, 0) == pytest.approx(.2)
    assert power.probability(20, 5, 0) > exp.probability(20, 5, 0)
    ids = np.arange(60)
    now = 4*power.half
    assert (power.review(ids, now, .1, .5) > 1).all()
    assert (exp.review(ids, now, .1, .5) == 1).all()


def test_power_daily_probes_match_explicit_days():
    start = np.array([0, .7, 1., 1.9, 7.5])
    end = np.array([0, 1., 2.5, 1.99, 173.])
    expected = [sum(.95/(1+(day-a)/3.) for day in range(int(a)+1, int(b)+1))
                for a,b in zip(start,end)]
    np.testing.assert_allclose(PowerStudents.daily_sum(start, end, 3., .05), expected)


def test_power_uses_same_history_for_both_policies_and_cli(capsys):
    args = dict(cards=15, events=10, days=15, seed=42, family="power", compare_traces=True)
    rows = evaluate(**args)
    assert rows != evaluate(**dict(args, family="exponential"))
    assert {r["model"] for r in rows} >= {"FSRS 6.3.0", "Screened trace"}
    assert all(r["test_events"] == 30 for r in rows)
    left = history(15, 10, 42, [FSRS, ScreenedTrace], family="power")
    right = history(15, 10, 42, [ScreenedTrace, FSRS], family="power")
    np.testing.assert_array_equal(left[3], right[3])
    main(["run", "--family", "power", "--cards", "15", "--days", "15", "--events", "10",
          "--seed", "42", "--json", "--compare-traces"])
    report = json.loads(capsys.readouterr().out)
    assert report["settings"]["family"] == "power"
    assert rows == report["results"]
    with pytest.raises(ValueError):
        evaluate(family="unknown")
