import math

import pytest

from db import models
from snn.neuron import LIFNeuron
from snn.scheduler import CardScheduler
from snn.stdp import apply_stdp
from ui.study import _apply_lateral_priming, _process_rating


@pytest.mark.parametrize("weight,hours", [(0, 4), (0.5, math.sqrt(4 * 720)), (1, 720)])
def test_interval_and_due_boundary(weight, hours):
    neuron = LIFNeuron(weight, 1, 0)
    assert neuron.next_interval_hours() == pytest.approx(hours)
    assert not neuron.is_due(hours * 3600 - 0.001)
    assert neuron.is_due(hours * 3600 + 0.001)
    assert neuron.leak(86400) == pytest.approx(1 / math.e)


def test_stdp_grades_and_legacy_state_round_trip():
    weights = [apply_stdp(0.5, grade) for grade in range(1, 5)]
    assert weights[0] < 0.5 < weights[1] < weights[2] < weights[3] <= 1
    state = {"w": 0.5, "V": 0.75, "t_last": 10}
    scheduler = CardScheduler.from_dict(state)
    assert scheduler.to_dict() == state
    assert scheduler.receive_lateral_spike(1, t_now=10)
    assert scheduler.to_dict() == dict(state, V=0)
    with pytest.raises(ValueError):
        apply_stdp(0.5, 0)


def test_linked_unseen_card_stays_due(tmp_path, monkeypatch):
    monkeypatch.setattr(models.time, "time", lambda: 1700000000)
    conn = models.get_connection(tmp_path / "cards.db")
    try:
        models.initialize_db(conn)
        deck = models.create_deck(conn, "Demo")
        source = models.create_card(conn, deck, "A", "answer")
        target = models.create_card(conn, deck, "B", "[[A]]")
        card = {"id": source}
        _process_rating(conn, card, CardScheduler(t_last=1700000000), 3)
        events = _apply_lateral_priming(conn, card, 3, deck)
        assert len(events) == 1
        state = models.get_snn_state(conn, target)
        assert state["v_mem"] == pytest.approx(0.3 * 0.75)
        assert state["review_count"] == 0
        assert models.get_snn_state(conn, source)["review_count"] == 1
        assert [c["id"] for c in models.get_due_cards(conn, deck)] == [target]
        assert len(models.get_review_history(conn)) == 1
    finally:
        conn.close()
