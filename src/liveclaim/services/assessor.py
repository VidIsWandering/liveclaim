"""T4 as a service (docs/03-ai.md): reads alerts, writes assessments with a level, citations and an explanation.

A Kafka consumer rather than a call from Spark: an LLM call takes tens of seconds on this CPU and would hold a whole
micro-batch. The alert reaches the dashboard at once, its assessment follows, and Kafka is the queue.

For each alert the nearest precedents give a vote and rules. The level is the higher of T2's and the vote, and the
articles follow the rules (`liveclaim.t4` has the numbers behind this). A close precedent needs no explanation
(cosine 0.92: 10.5% of claims, level right 0.89); otherwise the LLM writes one sentence, or a template does if it
fails, so an assessment never waits on the LLM for anything but wording. The 4B model's sentences are weak (it calls
plain claims "like a medicine"), so the moderator sees the reviewed reason of the closest same-level claim first and
the sentence as an unreviewed draft. Only people create precedents: a decision on lc.review enters the store, and
the machine's own output does not, so an unreviewed call cannot become a standard.

    python -m liveclaim.services.assessor
"""

from __future__ import annotations

import json
import os
import threading
import time

import requests
from confluent_kafka import Consumer, Producer

from liveclaim.embed import Embedder
from liveclaim.legal import load_chunks
from liveclaim.precedents import PrecedentStore
from liveclaim.t4 import (
    Precedent,
    articles_of,
    combine,
    parse_reply,
    request_body,
    system_prompt,
    template_reason,
    user_prompt,
    vote,
)

CACHE_SCORE = 0.92
NEIGHBOURS = 7
SHOWN = 3
MAX_ARTICLES = 3


def reusable(near: list[Precedent]) -> Precedent | None:
    """A precedent close enough to reuse; a moderator's decision comes first."""
    close = [p for p in near if p.score >= CACHE_SCORE]
    return next((p for p in close if p.source == "moderator"), close[0] if close else None)


def chunk_view(ids: list[str], chunks: dict) -> list[dict]:
    """Citations as the moderator reads them, verbatim; an id may name all the chunks of an article."""
    out = []
    for cid in ids:
        out += [{"id": c.id, "citation": c.citation, "text": c.text, "status": c.status} for i, c in chunks.items()
                if i == cid or i.startswith(cid + ":")][:2]
    return out


class Assessor:
    def __init__(self, embed, store, llm, chunks: dict):
        self.embed = embed
        self.store = store
        self.llm = llm  # (system, user) -> reply dict
        self.chunks = chunks
        self.system = system_prompt(chunks)

    def assess(self, alert: dict) -> dict:
        claim = alert["texts"][-1]
        near = self.store.search(self.embed.query(claim), NEIGHBOURS)
        voted, rules = vote(near)
        hit = reusable(near)
        if hit:
            voted, rules = hit.risk, list(hit.rules)
        risk = combine(alert.get("risk"), voted)
        articles = chunk_view(articles_of(rules)[:MAX_ARTICLES], self.chunks)
        reason, source = (f'Gần giống tiền lệ đã có: "{hit.text}".', "precedent") if hit else self._explain(alert, claim, risk, articles, near)
        reviewed = next((p for p in near if p.why and p.risk == risk), None)
        return {"v": 1, "alert_id": alert["alert_id"], "session_id": alert["session_id"], "risk": risk, "reason": reason,
                "reviewed_reason": reviewed.why if reviewed else None, "reviewed_claim": reviewed.text if reviewed else None,
                "source": source, "t2_risk": alert.get("risk"), "vote_risk": voted, "agree": voted == alert.get("risk"),
                "articles": articles,
                "precedents": [{"text": p.text, "risk": p.risk, "score": round(p.score, 3), "source": p.source}
                               for p in near[:SHOWN]],
                "emitted_ms": alert.get("emitted_ms"), "assessed_ms": int(time.time() * 1000)}

    def _explain(self, alert: dict, claim: str, risk: str, articles: list, near: list[Precedent]) -> tuple[str, str]:
        cited = [f"{a['citation']}: {a['text']}" for a in articles]
        try:
            return self.llm(self.system, user_prompt(claim, alert.get("aspect") or "", alert.get("product"), risk, cited, near)), "llm"
        except (requests.RequestException, ValueError, KeyError) as e:
            print(f"assessor: no LLM explanation: {e!r}", flush=True)
            return template_reason(risk, near), "template"

    def review(self, decision: dict) -> None:
        """A moderator's decision becomes the precedent for this claim."""
        for text in decision["texts"]:
            self.store.upsert([(self.embed.passage(text), {
                "text": text, "risk": decision["risk"], "rules": decision.get("rules", []),
                "aspect": decision.get("aspect"), "source": "moderator"})])


def http_llm(url: str):
    def call(system: str, user: str) -> str:
        res = requests.post(f"{url}/v1/chat/completions", json=request_body(system, user), timeout=300)
        res.raise_for_status()
        return parse_reply(res.json()["choices"][0]["message"]["content"])
    return call


def review_loop(assessor: Assessor, kafka: str) -> None:
    """Its own consumer and thread: a moderator's decision must not queue behind LLM calls."""
    consumer = Consumer({"bootstrap.servers": kafka, "group.id": "lc-assessor-reviews", "enable.auto.commit": False,
                         "auto.offset.reset": "earliest"})
    consumer.subscribe(["lc.review"])
    while True:
        message = consumer.poll(1.0)
        if message is None or message.error():
            continue
        assessor.review(json.loads(message.value()))
        consumer.commit(message, asynchronous=False)


def main() -> None:
    kafka = os.environ.get("KAFKA", "kafka:9092")
    store = PrecedentStore(os.environ.get("QDRANT_URL", "http://qdrant:6333"))
    store.ensure()
    assessor = Assessor(Embedder(os.environ.get("EMBED_MODEL", "/models/embed/multilingual-e5-small")), store,
                        http_llm(os.environ.get("LLM_URL", "http://llm:8080")), {c.id: c for c in load_chunks()})
    threading.Thread(target=review_loop, args=(assessor, kafka), daemon=True).start()
    consumer = Consumer({"bootstrap.servers": kafka, "group.id": "lc-assessor", "enable.auto.commit": False,
                         "auto.offset.reset": "earliest", "max.poll.interval.ms": 900000})
    consumer.subscribe(["lc.alert"])
    producer = Producer({"bootstrap.servers": kafka, "enable.idempotence": True})
    print("assessor: ready", flush=True)
    while True:
        message = consumer.poll(1.0)
        if message is None or message.error():
            continue
        out = assessor.assess(json.loads(message.value()))
        producer.produce("lc.assessment", key=out["session_id"], value=json.dumps(out, ensure_ascii=False).encode())
        producer.flush(10)
        consumer.commit(message, asynchronous=False)


if __name__ == "__main__":
    main()
