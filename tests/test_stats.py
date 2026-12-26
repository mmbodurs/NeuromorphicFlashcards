import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from db import models
from snn.scheduler import CardScheduler
from ui import stats


def test_scoped_history_filters_before_limit(tmp_path, monkeypatch):
    conn = models.get_connection(tmp_path / "cards.db")
    try:
        models.initialize_db(conn)
        for index in range(2):
            monkeypatch.setattr(models.time, "time", lambda: 1000 + index)
            deck = models.create_deck(conn, str(index))
            card = models.create_card(conn, deck, str(index), "answer")
            models.log_review(conn, card, 3, .1, .2, 4)
        assert models.get_review_history(conn, limit=1, deck_id=1)[0]["deck_id"] == 1
        assert models.get_review_history(conn, limit=1)[0]["deck_id"] == 2
    finally:
        conn.close()


def test_interval_examples_do_not_accumulate_simulation_time():
    rows = stats.interval_examples([3]*4)
    np.testing.assert_array_equal(rows["SM-2"][:3], [1, 6, 15])
    model = CardScheduler(t_last=0)
    expected = []
    for index in range(4):
        model.review(3, index*86400)
        expected.append(model.neuron.next_interval_hours()/24)
    assert rows["Legacy SNN"] == pytest.approx(expected)


def test_statistics_page_displays_selected_deck_only(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "DB_PATH", tmp_path / "cards.db")
    conn = models.get_connection()
    try:
        models.initialize_db(conn)
        for name in ("Alpha", "Beta"):
            deck = models.create_deck(conn, name)
            card = models.create_card(conn, deck, name, "demo")
            models.update_snn_state(conn, card, .2, 0, 1000)
            models.log_review(conn, card, 3, .1, .2, 4)
    finally:
        conn.close()
    page = AppTest.from_string(
        "from ui.stats import render\nrender()", default_timeout=90).run()
    assert not page.exception
    assert page.dataframe[0].value["Deck"].tolist() == ["Alpha"]
    page.selectbox[0].select("Beta").run()
    assert not page.exception
    assert page.dataframe[0].value["Deck"].tolist() == ["Beta"]
