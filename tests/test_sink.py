import pytest

pytest.importorskip("psycopg")

from liveclaim.services.sink import ALERT, ASSESSMENT, SESSION, VERDICT, statement


def test_end_message_marks_the_session_ended():
    sql, row = statement("lc.session", {"session_id": "s", "type": "end", "t_ms": 5})
    assert sql is SESSION and row["ended"] is True and row["title"] is None


def test_start_message_does_not_end_it():
    assert statement("lc.session", {"session_id": "s", "type": "start", "title": "x", "t_ms": 0})[1]["ended"] is False


def test_topics_map_to_their_upsert():
    assert statement("lc.verdict", {"claim_id": "c"})[0] is VERDICT
    assert statement("lc.alert", {"alert_id": "a"})[0] is ALERT


def test_an_assessment_stores_its_lists_as_json():
    sql, row = statement("lc.assessment", {"alert_id": "a", "articles": [{"id": "x"}], "precedents": []})
    assert sql is ASSESSMENT and row["articles"].obj == [{"id": "x"}] and row["drafted_ms"] is None


def test_a_replayed_first_assessment_does_not_erase_the_draft():
    assert "WHERE assessments.drafted_ms IS NULL OR EXCLUDED.drafted_ms IS NOT NULL" in ASSESSMENT


def test_an_existing_alert_keeps_the_moderators_decision():
    assert "DO NOTHING" in ALERT


def test_unknown_topic_is_an_error():
    with pytest.raises(ValueError):
        statement("lc.other", {})
