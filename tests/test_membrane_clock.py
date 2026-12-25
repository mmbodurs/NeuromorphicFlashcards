import math

import pytest

from db import models
from snn.scheduler import CardScheduler
from ui.study import _apply_lateral_priming


def test_subthreshold_inputs_decay_once_across_reload():
    scheduler = CardScheduler(weight=0.4, v_mem=0.2, t_last=0)
    due = scheduler.neuron.next_review_timestamp()
    assert not scheduler.receive_lateral_spike(1, t_now=86400)
    scheduler = CardScheduler.from_dict(scheduler.to_dict())
    assert not scheduler.receive_lateral_spike(1, t_now=2*86400)
    expected = 0.2*math.exp(-2) + 0.3*math.exp(-1) + 0.3
    assert scheduler.neuron.V == pytest.approx(expected)
    assert scheduler.neuron.leak(2*86400) == pytest.approx(expected)
    assert scheduler.neuron.next_review_timestamp() == due


@pytest.mark.parametrize("grade,time", [(0, 2000), (3, 999), (3, math.nan)])
def test_rejected_review_preserves_state(grade, time):
    scheduler = CardScheduler(weight=0.5, v_mem=0.4, t_last=1000)
    original = scheduler.to_dict()
    with pytest.raises(ValueError):
        scheduler.review(grade, time)
    assert scheduler.to_dict() == original


def test_preexisting_database_and_multiple_ui_priming_events(tmp_path, monkeypatch):
    clock = [1000.]
    monkeypatch.setattr(models.time, "time", lambda: clock[0])
    conn = models.get_connection(tmp_path / "old.db")
    try:
        conn.execute("""CREATE TABLE snn_state (
            card_id INTEGER PRIMARY KEY REFERENCES cards(id) ON DELETE CASCADE,
            weight REAL NOT NULL, v_mem REAL NOT NULL, t_last REAL NOT NULL,
            review_count INTEGER NOT NULL DEFAULT 0)""")
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("INSERT INTO snn_state VALUES (99, .6, .2, 1000, 3)")
        conn.commit()
        conn.execute("PRAGMA foreign_keys=ON")
        models.initialize_db(conn)
        models.initialize_db(conn)
        old = models.get_snn_state(conn, 99)
        assert (old["weight"], old["v_mem"], old["t_last"], old["review_count"]) == (.6, .2, 1000, 3)
        deck = models.create_deck(conn, "demo")
        source = models.create_card(conn, deck, "a", "answer")
        target = models.create_card(conn, deck, "b", "[[a]]")
        for _ in range(2):
            clock[0] += 86400
            _apply_lateral_priming(conn, {"id": source}, 4, deck)
        row = models.get_snn_state(conn, target)
        assert row["v_mem"] == pytest.approx(0.3/math.e + 0.3)
        assert row["t_last"] == 1000 and row["review_count"] == 0
    finally:
        conn.close()
