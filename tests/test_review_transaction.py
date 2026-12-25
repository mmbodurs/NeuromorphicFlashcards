import sqlite3

import pytest

from db import models
from ui import study


def test_review_and_linked_signals_commit_or_roll_back_together(tmp_path, monkeypatch):
    monkeypatch.setattr(models.time, "time", lambda: 1_700_000_000)
    conn = models.get_connection(tmp_path / "demo.db")
    try:
        models.initialize_db(conn)
        deck = models.create_deck(conn, "Synthetic")
        source = models.create_card(conn, deck, "A", "x")
        target = models.create_card(conn, deck, "B", "[[A]]")
        source_before = dict(models.get_snn_state(conn, source))
        target_before = dict(models.get_snn_state(conn, target))
        conn.execute(f"""CREATE TEMP TRIGGER fail_signal BEFORE UPDATE ON snn_state
            WHEN NEW.card_id = {target} BEGIN SELECT RAISE(ABORT, 'test signal failure'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="test signal failure"):
            study._review_with_links(conn, {"id": source}, 3, deck)
        assert dict(models.get_snn_state(conn, source)) == source_before
        assert dict(models.get_snn_state(conn, target)) == target_before
        assert not models.get_review_history(conn)
        assert not conn.in_transaction
        conn.execute("DROP TRIGGER fail_signal")
        events = study._review_with_links(conn, {"id": source}, 3, deck)
        assert len(events) == 1
        row, = models.get_review_history(conn)
        assert row["reviewed_at"] == models.get_snn_state(conn, source)["t_last"]
        assert models.get_snn_state(conn, source)["review_count"] == 1
        assert models.get_snn_state(conn, target)["review_count"] == 0
        assert not conn.in_transaction
    finally:
        conn.close()
