import json

import numpy as np
import pytest

from benchmark.__main__ import main
from benchmark.arena import scores
from benchmark.calibration import Logistic, CalibratedTrace, compare, frontier, fit
from benchmark.policies import ScreenedTrace


def test_calibration_is_monotone_invertible_and_improves_biased_predictions():
    p = np.repeat([.1, .4, .7], 10)
    y = np.concatenate([np.arange(10) < k for k in (4, 7, 9)])
    model = fit(p, y)
    assert np.all(np.diff(model([0, .25, .5, .75, 1])) > 0)
    assert model(model.inverse(.9)) == pytest.approx(.9)
    assert scores(y, model(p))[0] < scores(y, p)[0]


@pytest.mark.parametrize("p,y", [([], []), ([.2], [2]), ([1.1], [1]), ([.5, .6], [1, 1])])
def test_bad_calibration_samples(p, y):
    with pytest.raises(ValueError):
        fit(p, y)


def test_schedule_uses_inverse_target_without_changing_learning():
    calibrated = CalibratedTrace(1, Logistic(1, .4), .9)
    base = ScreenedTrace(1)
    now = np.array([0.])
    delay = calibrated.update([0], now, [3])
    assert delay > base.update([0], now, [3])
    assert calibrated.predict([0], delay)[0] == pytest.approx(.9)
    for m in (base, calibrated):
        m.update([0], np.array([2.]), [3])
    np.testing.assert_allclose(calibrated.slow, base.slow)


def test_frontier_excludes_dominated_and_breaks_ties():
    rows = [dict(reviews_per_card=w, min_profile=r) for w, r in [(3,.95),(1,.8),(3,.9),(2,.8)]]
    assert frontier(rows) == [rows[1], rows[0]]


def test_disjoint_fit_and_test_seeds_and_fixed_coefficients():
    with pytest.raises(ValueError):
        compare([1, 2], [2, 3], cards=20, days=4)
    a = compare([4, 5], [7], cards=20, days=5)
    b = compare([4, 5], [8], cards=20, days=5)
    assert a["fit"] == b["fit"]
    assert a["before"]["target"] == a["after"]["target"] == .90
    assert len(a["curve"]) >= 3
    assert a["after"] in a["curve"]
    assert a["pareto"] == frontier(a["curve"])


def test_calibration_cli_has_paired_metrics(capsys, tmp_path):
    plot = tmp_path / "curve.png"
    main(["calibrate", "--cards", "30", "--days", "5", "--seeds", "20", "21", "--plot", str(plot)])
    assert plot.read_bytes().startswith(b"\x89PNG")
    report = json.loads(capsys.readouterr().out)
    assert report["test_seeds"] == [20, 21]
    for row in [report["before"], report["after"]]:
        assert row["log_loss"] >= 0 and 0 <= row["rmse"] <= 1
        assert 0 <= row["min_profile"] <= row["retention"] <= 1
