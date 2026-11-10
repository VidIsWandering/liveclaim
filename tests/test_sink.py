import pytest

pytest.importorskip("psycopg")

from liveclaim.services.sink import ALERT, ASSESSMENT, SESSION, VERDICT, VISION, statement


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


def test_a_vlm_answer_marks_the_claims_and_alerts_of_its_utterance_only_when_it_has_a_product():
    sql, row = statement("lc.vision", {"session_id": "s", "utterance_id": "u", "product": None, "status": "stale"})
    assert sql is VISION and row["product"] is None
    assert VISION.count("%(product)s::text IS NOT NULL") == 2 and "vision = EXCLUDED" not in VERDICT


def test_unknown_topic_is_an_error():
    with pytest.raises(ValueError):
        statement("lc.other", {})


def test_no_consumer_is_left_open_when_a_start_fails(monkeypatch):
    import psycopg

    from liveclaim.services import sink

    made = []

    class FakeConsumer:
        def __init__(self, conf):
            self.closed = False
            made.append(self)

        def subscribe(self, topics):
            raise OSError("broker down")

        def close(self):
            self.closed = True

    def no_database(url):
        raise psycopg.OperationalError("starting up")

    monkeypatch.setenv("DATABASE_URL", "postgresql://x")
    monkeypatch.setattr(sink, "Consumer", FakeConsumer)
    monkeypatch.setattr(sink.psycopg, "connect", no_database)
    with pytest.raises(psycopg.OperationalError):
        sink.run()
    assert made == []

    class FakeDb:
        def __enter__(self):
            return self

        def execute(self, sql):
            pass

        def commit(self):
            pass

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(sink.psycopg, "connect", lambda url: FakeDb())
    with pytest.raises(OSError):
        sink.run()
    assert len(made) == 1 and made[0].closed


def test_a_signal_is_upserted_by_comment_id():
    from liveclaim.services.sink import SIGNAL, TOPICS
    assert statement("lc.signal", {"comment_id": "s:1"})[0] is SIGNAL and "lc.signal" in TOPICS
    assert "ON CONFLICT (comment_id)" in SIGNAL
