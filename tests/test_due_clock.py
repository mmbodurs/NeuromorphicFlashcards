import math
import pytest

from db import models
from snn.neuron import LIFNeuron


@pytest.mark.parametrize("weight", [0, 0.05, 0.5, 1])
def test_database_and_model_agree_at_due_boundary(tmp_path, weight):
    conn = models.get_connection(tmp_path / "due.db")
    try:
        models.initialize_db(conn)
        deck = models.create_deck(conn, "demo")
        card = models.create_card(conn, deck, "due", "sample")
        models.update_snn_state(conn, card, weight, 0, 1700000000)
        due = LIFNeuron(weight, 0, 1700000000).next_review_timestamp()
        assert not models.get_due_cards(conn, deck, math.nextafter(due, -math.inf))
        assert [r["id"] for r in models.get_due_cards(conn, deck, due)] == [card]
        assert models.get_next_due_timestamp(conn, deck) == due
        models.delete_card(conn, card)
        assert models.get_next_due_timestamp(conn, deck) is None
    finally:
        conn.close()
