import json

import numpy as np
import pytest

from benchmark.__main__ import main
from benchmark.ablation import (ablate, cohort, input_step, link_graph, readout,
                                should_review, source_history)
from benchmark.arena import _workload
from benchmark.policies import ScreenedTrace


def test_prerequisites_have_no_self_edges_within_distinct_layers():
    edges = link_graph(24, 9)
    assert edges.shape == (24, 3)
    assert all(len(set(e)) == 3 for e in edges)
    np.testing.assert_array_equal(np.bincount(edges.ravel()), np.full(24, 3))
    assert all(not set(left).intersection(right)
               for left, right in zip(edges, np.roll(edges, 12, axis=0)))
    np.testing.assert_array_equal(edges, link_graph(24, 9))
    assert not np.array_equal(edges, link_graph(24, 2))


def test_causal_impulses_leak_and_spike_reset():
    voltage, spikes = input_step(np.array([0., .9, .5]),
                                 np.array([[4,0,0],[4,4,4],[0,0,0]]))
    assert voltage == pytest.approx([.3, 0, .5/np.e])
    assert spikes.tolist() == [False, True, False]
    days = source_history(21, 10, 2)
    longer = source_history(21, 15, 2)
    for short, long in zip(days, longer):
        np.testing.assert_array_equal(short, long[:10])


def test_membrane_changes_prediction_and_defers_review_with_hard_cap():
    p = np.array([.89, .89, .89])
    result = readout(p, np.array([0., .5, .5]), .8)
    assert result[0] == pytest.approx(p[0])
    assert result[1] > .90
    assert should_review(result, np.array([1., 1., 30.])).tolist() == [True, False, True]
    np.testing.assert_allclose(readout(p, np.ones(3), 0.), p)


def test_disabled_membrane_exactly_matches_trace_and_controls():
    result = cohort(40, 30, 23, transfer=.25, beta=0.)
    assert result["trace"] == result["linked"] == result["shuffled"]
    assert result["trace"]["test_events"] == 80


def test_no_transfer_trace_matches_independent_daily_probes():
    row = cohort(60, 30, 12, transfer=0.)["trace"]
    ref = _workload(ScreenedTrace, 60, 30, 12, sessions_per_day=1)
    assert row["retention"] == pytest.approx(ref["retention"])
    assert row["reviews_per_card"] == ref["reviews_per_card"]


def test_ablation_keeps_same_questions_and_includes_negative_controls(capsys):
    main(["ablate", "--cards", "24", "--days", "30", "--seeds", "1", "2"])
    report = json.loads(capsys.readouterr().out)
    assert report == ablate([1,2], cards=24, days=30)
    for key in ("null", "transfer"):
        rows = report[key]["models"]
        assert set(rows) == {"trace", "linked", "shuffled"}
        assert len({r["observed"] for r in rows.values()}) == 1
        assert rows["linked"]["reviews_per_card"] != rows["trace"]["reviews_per_card"]
        assert rows["linked"]["log_loss"] != rows["shuffled"]["log_loss"]
        delta = report[key]["linked_minus_trace"]["log_loss"]
        assert delta["mean"] == pytest.approx(rows["linked"]["log_loss"]-rows["trace"]["log_loss"])
        assert delta["low"] <= delta["mean"] <= delta["high"]


@pytest.mark.parametrize("seeds,n,d", [([],10,30),([4,4],12,30),([3],4,30),([1],10,2)])
def test_invalid_ablation(seeds,n,d):
    with pytest.raises(ValueError):
        ablate(seeds, cards=n, days=d)
