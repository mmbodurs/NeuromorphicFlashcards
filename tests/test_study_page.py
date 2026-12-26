from pathlib import Path

from streamlit.testing.v1 import AppTest

from db import models


def test_study_queue_refreshes_edited_and_removed_cards(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "DB_PATH", tmp_path / "cards.db")
    conn = models.get_connection()
    try:
        models.initialize_db(conn)
        deck = models.create_deck(conn, "Practice")
        first = models.create_card(conn, deck, "First", "one")
        second = models.create_card(conn, deck, "Second", "two")
        page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90).run()
        assert not page.exception
        assert any("First" in m.value for m in page.markdown)
        models.update_card(conn, first, "Revised prompt", "one")
        page.run()
        assert any("Revised prompt" in m.value for m in page.markdown)
        page.button[0].click().run()
        models.delete_card(conn, first)
        page.run()
        assert not page.exception
        assert any("Second" in m.value for m in page.markdown)
        assert any(b.label == "Show Answer" for b in page.button)
        page.button[0].click().run()
        page.button(key="rate_3").click().run()
        assert not page.exception
        assert [r["card_id"] for r in models.get_review_history(conn)] == [second]
        third = models.create_card(conn, deck, "Third", "three")
        page.run()
        assert not page.exception
        assert any("Third" in m.value for m in page.markdown)
        assert models.get_snn_state(conn, third)["review_count"] == 0
    finally:
        conn.close()
