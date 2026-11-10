"""Kafka to PostgreSQL for the dashboard (docs/04-he-thong.md §1, principle 5: the fast path).

A plain consumer, not a Spark query: the alert path should not wait for a micro-batch, and the worker
cores are the scarce resource. Offsets are committed after the rows are written, so a crash replays
messages; every write is an upsert by id, so a replay changes nothing. A moderator's decision survives,
because an alert that exists is left alone.

    python -m liveclaim.services.sink
"""

from __future__ import annotations

import json
import os
import time

import psycopg
from confluent_kafka import Consumer
from psycopg.types.json import Jsonb

TOPICS = ["lc.session", "lc.keyframe", "lc.verdict", "lc.signal", "lc.alert", "lc.assessment", "lc.vision"]
BATCH = 200

SESSION = """
INSERT INTO sessions (session_id, channel_code, group_name, title, started_ms, last_ms, ended)
VALUES (%(session_id)s, %(channel_code)s, %(group)s, %(title)s, %(started_ms)s, %(t_ms)s, %(ended)s)
ON CONFLICT (session_id) DO UPDATE SET last_ms = GREATEST(sessions.last_ms, EXCLUDED.last_ms),
    ended = EXCLUDED.ended OR (sessions.ended AND EXCLUDED.last_ms <= sessions.last_ms)
"""
KEYFRAME = """
INSERT INTO keyframes (session_id, t_ms, image_path) VALUES (%(session_id)s, %(t_ms)s, %(image_path)s)
ON CONFLICT DO NOTHING
"""
VERDICT = """
INSERT INTO claims (claim_id, session_id, utterance_id, start_ms, end_ms, text, aspect, risk, risk_score, product,
    product_score, pinned, rules, basis, emitted_ms, transcribed_ms, claimed_ms, judged_ms)
VALUES (%(claim_id)s, %(session_id)s, %(utterance_id)s, %(start_ms)s, %(end_ms)s, %(text)s, %(aspect)s, %(risk)s,
    %(risk_score)s, %(product)s, %(product_score)s, %(pinned)s, %(rules)s, %(basis)s, %(emitted_ms)s,
    %(transcribed_ms)s, %(claimed_ms)s, %(judged_ms)s)
ON CONFLICT (claim_id) DO UPDATE SET risk = EXCLUDED.risk, risk_score = EXCLUDED.risk_score,
    product = EXCLUDED.product, product_score = EXCLUDED.product_score, pinned = EXCLUDED.pinned,
    rules = EXCLUDED.rules, basis = EXCLUDED.basis, emitted_ms = EXCLUDED.emitted_ms,
    transcribed_ms = EXCLUDED.transcribed_ms, claimed_ms = EXCLUDED.claimed_ms, judged_ms = EXCLUDED.judged_ms
"""
SIGNALS_TABLE = """
CREATE TABLE IF NOT EXISTS signals (
    comment_id  text PRIMARY KEY,
    session_id  text NOT NULL,
    t_ms        bigint NOT NULL,
    text        text,
    intent      text NOT NULL,
    product     text,
    emitted_ms  bigint,
    signaled_ms bigint
);
CREATE INDEX IF NOT EXISTS signals_session ON signals (session_id, t_ms)
"""  # also in infra/postgres/init.sql; created here too, since init.sql only runs on an empty volume
SIGNAL = """
INSERT INTO signals (comment_id, session_id, t_ms, text, intent, product, emitted_ms, signaled_ms)
VALUES (%(comment_id)s, %(session_id)s, %(t_ms)s, %(text)s, %(intent)s, %(product)s, %(emitted_ms)s, %(signaled_ms)s)
ON CONFLICT (comment_id) DO UPDATE SET intent = EXCLUDED.intent, product = EXCLUDED.product,
    emitted_ms = EXCLUDED.emitted_ms, signaled_ms = EXCLUDED.signaled_ms
"""
NEW_COLUMNS = """
ALTER TABLE claims ADD COLUMN IF NOT EXISTS vision text;
ALTER TABLE alerts ADD COLUMN IF NOT EXISTS vision text;
ALTER TABLE assessments ADD COLUMN IF NOT EXISTS requested_ms bigint
"""  # in init.sql too
VISION = """
WITH c AS (UPDATE claims SET vision = %(product)s
           WHERE session_id = %(session_id)s AND utterance_id = %(utterance_id)s AND %(product)s::text IS NOT NULL)
UPDATE alerts SET vision = %(product)s
WHERE session_id = %(session_id)s AND utterance_id = %(utterance_id)s AND %(product)s::text IS NOT NULL
"""  # the VLM's answer about the utterance asked; a stale or failed request has no product and changes nothing
ALERT = """
INSERT INTO alerts (alert_id, kind, session_id, product, risk, claim_ids, texts, rules, basis, utterance_id, start_ms,
    end_ms, emitted_ms, created_ms)
VALUES (%(alert_id)s, %(kind)s, %(session_id)s, %(product)s, %(risk)s, %(claim_ids)s, %(texts)s, %(rules)s, %(basis)s,
    %(utterance_id)s, %(start_ms)s, %(end_ms)s, %(emitted_ms)s, %(created_ms)s)
ON CONFLICT (alert_id) DO NOTHING
"""
ASSESSMENT = """
INSERT INTO assessments (alert_id, risk, reason, reviewed_reason, reviewed_claim, source, t2_risk, vote_risk, agree, articles,
    precedents, emitted_ms, assessed_ms, drafted_ms, requested_ms)
VALUES (%(alert_id)s, %(risk)s, %(reason)s, %(reviewed_reason)s, %(reviewed_claim)s, %(source)s, %(t2_risk)s, %(vote_risk)s,
    %(agree)s, %(articles)s, %(precedents)s, %(emitted_ms)s, %(assessed_ms)s, %(drafted_ms)s, %(requested_ms)s)
ON CONFLICT (alert_id) DO UPDATE SET risk = EXCLUDED.risk, reason = EXCLUDED.reason, reviewed_reason = EXCLUDED.reviewed_reason,
    reviewed_claim = EXCLUDED.reviewed_claim, source = EXCLUDED.source, t2_risk = EXCLUDED.t2_risk,
    vote_risk = EXCLUDED.vote_risk, agree = EXCLUDED.agree, articles = EXCLUDED.articles, precedents = EXCLUDED.precedents,
    assessed_ms = EXCLUDED.assessed_ms, drafted_ms = EXCLUDED.drafted_ms,
    requested_ms = COALESCE(EXCLUDED.requested_ms, assessments.requested_ms)
WHERE assessments.drafted_ms IS NULL OR EXCLUDED.drafted_ms IS NOT NULL  -- a replayed first message keeps the draft
"""


def statement(topic: str, row: dict) -> tuple[str, dict]:
    """The upsert of one message."""
    if topic == "lc.session":
        return SESSION, {"title": None, **row, "ended": row.get("type") == "end"}
    if topic == "lc.keyframe":
        return KEYFRAME, row
    if topic == "lc.verdict":
        return VERDICT, row
    if topic == "lc.signal":
        return SIGNAL, row
    if topic == "lc.alert":
        return ALERT, row
    if topic == "lc.vision":
        return VISION, row
    if topic == "lc.assessment":
        return ASSESSMENT, {"drafted_ms": None, "requested_ms": None, **row, "articles": Jsonb(row["articles"]),
                            "precedents": Jsonb(row["precedents"])}
    raise ValueError(topic)


def run() -> None:
    """One connection to each side. The database comes first and the consumer is always closed: a consumer left open
    after a failed start stays in the group holding partitions it never reads (seen 07/11 after a WSL restart,
    when PostgreSQL came up last and 25 such consumers stalled the sink)."""
    with psycopg.connect(os.environ["DATABASE_URL"]) as db:
        db.execute(SIGNALS_TABLE)
        db.execute(NEW_COLUMNS)
        db.commit()
        consumer = Consumer({"bootstrap.servers": os.environ.get("KAFKA", "kafka:9092"), "group.id": "lc-sink",
                             "enable.auto.commit": False, "auto.offset.reset": "earliest"})
        try:
            consumer.subscribe(TOPICS)
            while True:
                messages = [m for m in consumer.consume(BATCH, timeout=0.5) if not m.error()]
                if not messages:
                    continue
                with db.transaction(), db.cursor() as cursor:
                    for m in messages:
                        cursor.execute(*statement(m.topic(), json.loads(m.value())))
                consumer.commit(asynchronous=False)
        finally:
            consumer.close()


def main() -> None:
    while True:  # the stack starts in any order; an outage of Kafka or the database is retried
        try:
            run()
        except (psycopg.OperationalError, OSError) as e:
            print(f"sink: {e!r}, retrying", flush=True)
            time.sleep(3)


if __name__ == "__main__":
    main()
