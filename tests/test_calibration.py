import numpy as np
import pytest

from benchmark.arena import fit_sm2_calibration, evaluate


def test_calibration_uses_only_training_counts_and_handles_empty_bins():
    calibration = fit_sm2_calibration([0.1, 0.12, 0.15, 8], [1, 1, 1, 0])
    probs = calibration.predict([0, 0.125, 1, 20])
    assert np.all((0 < probs) & (probs < 1))
    assert probs[0] == probs[1] and probs[0] > probs[2] > probs[3]
    first = probs.copy()
    calibration.predict([100, 100, 100])
    np.testing.assert_array_equal(first, calibration.predict([0, 0.125, 1, 20]))


def test_sm2_calibration_is_labeled_separately_from_native_metrics():
    rows = evaluate(cards=8, events=10, days=6, seed=2)
    sm2 = next(r for r in rows if r["model"] == "SM-2")
    assert sm2["log_loss"] is None
    learned = sm2["calibration"]
    assert learned["model"] == "SM-2 + fitted recall"
    assert learned["training_events"] == 5 * 8
    assert 0 <= learned["rmse"] <= 1 and learned["log_loss"] > 0
    assert "calibration" not in next(r for r in rows if r["model"] == "Dual trace")


@pytest.mark.parametrize("outcomes, probabilities", [
    ([], []), ([1, 2], [0.5, 0.5]), ([0, 1], [1.5, 1]), ([1], [np.nan]),
    ([[0], [1]], [0.2, 0.4]), ([np.inf], [0.5]),
])
def test_scores_reject_invalid_or_broadcast_inputs(outcomes, probabilities):
    from benchmark.arena import scores
    with pytest.raises(ValueError):
        scores(outcomes, probabilities)
