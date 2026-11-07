"""T4 as a service (docs/03-ai.md): reads alerts, writes assessments with reasoning and verbatim citations.

A Kafka consumer rather than a call from Spark: an LLM call takes tens of seconds on this CPU and would hold a
whole micro-batch. The alert reaches the dashboard at once, its legal assessment follows, and Kafka is the queue.

Cascade for each alert: a close precedent is reused without the LLM (cosine 0.92: 10.5% of claims, level right
0.89, measured 07/11/2026); otherwise the LLM decides with the nearest precedents; if it fails, the precedents'
vote stands, so an alert is never left without an assessment. Results become precedents. A moderator's decision
arrives on lc.review and overrides them.

    python -m liveclaim.services.assessor
"""

from __future__ import annotations

import json
import os
import time

import requests
from confluent_kafka import Consumer, Producer

from liveclaim.embed import Embedder
from liveclaim.legal import load_chunks
from liveclaim.precedents import PrecedentStore
from liveclaim.t4 import (
    Precedent,
    articles_of,
    parse_reply,
    request_body,
    system_prompt,
    user_prompt,
    vote,
)

CACHE_SCORE = 0.92
NEIGHBOURS = 7
IN_PROMPT = 5
SHOWN = 3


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
        vector = self.embed.query(claim)
        near = self.store.search(vector, NEIGHBOURS)
        hit = reusable(near)
        if hit:
            result = {"risk": hit.risk, "articles": articles_of(list(hit.rules)), "source": "precedent",
                      "reason": f"Gần giống tiền lệ đã có: \"{hit.text}\"."}
        else:
            result = self._ask(alert, claim, near)
        if result["source"] == "llm":
            self.store.upsert([(self.embed.passage(claim), {
                "text": claim, "risk": result["risk"], "rules": list(alert.get("rules", [])),
                "aspect": alert.get("aspect"), "source": "llm"})])
        return {"v": 1, "alert_id": alert["alert_id"], "session_id": alert["session_id"], "risk": result["risk"],
                "reason": result["reason"], "source": result["source"],
                "articles": chunk_view(result["articles"], self.chunks),
                "precedents": [{"text": p.text, "risk": p.risk, "score": round(p.score, 3), "source": p.source}
                               for p in near[:SHOWN]],
                "emitted_ms": alert.get("emitted_ms"), "assessed_ms": int(time.time() * 1000)}

    def _ask(self, alert: dict, claim: str, near: list[Precedent]) -> dict:
        try:
            user = user_prompt(claim, alert.get("aspect") or "", alert.get("product"), near[:IN_PROMPT])
            return {**self.llm(self.system, user), "source": "llm"}
        except (requests.RequestException, ValueError, KeyError) as e:
            print(f"assessor: LLM failed, using the precedents' vote: {e!r}", flush=True)
            risk, rules = vote(near)
            return {"risk": risk or alert.get("risk"), "articles": articles_of(rules), "source": "vote",
                    "reason": "LLM không phản hồi; mức rủi ro lấy theo đa số tiền lệ gần nhất."}

    def review(self, decision: dict) -> None:
        """A moderator's decision becomes the precedent for this claim."""
        for text in decision["texts"]:
            self.store.upsert([(self.embed.passage(text), {
                "text": text, "risk": decision["risk"], "rules": decision.get("rules", []),
                "aspect": decision.get("aspect"), "source": "moderator"})])


def http_llm(url: str):
    def call(system: str, user: str) -> dict:
        res = requests.post(f"{url}/v1/chat/completions", json=request_body(system, user), timeout=300)
        res.raise_for_status()
        return parse_reply(res.json()["choices"][0]["message"]["content"])
    return call


def main() -> None:
    kafka = os.environ.get("KAFKA", "kafka:9092")
    store = PrecedentStore(os.environ.get("QDRANT_URL", "http://qdrant:6333"))
    store.ensure()
    assessor = Assessor(Embedder(os.environ.get("EMBED_MODEL", "/models/embed/multilingual-e5-small")), store,
                        http_llm(os.environ.get("LLM_URL", "http://llm:8080")), {c.id: c for c in load_chunks()})
    consumer = Consumer({"bootstrap.servers": kafka, "group.id": "lc-assessor", "enable.auto.commit": False,
                         "auto.offset.reset": "earliest", "max.poll.interval.ms": 900000})
    consumer.subscribe(["lc.alert", "lc.review"])
    producer = Producer({"bootstrap.servers": kafka, "enable.idempotence": True})
    print("assessor: ready", flush=True)
    while True:
        message = consumer.poll(1.0)
        if message is None or message.error():
            continue
        row = json.loads(message.value())
        if message.topic() == "lc.review":
            assessor.review(row)
        else:
            out = assessor.assess(row)
            producer.produce("lc.assessment", key=out["session_id"], value=json.dumps(out, ensure_ascii=False).encode())
            producer.flush(10)
        consumer.commit(message, asynchronous=False)


if __name__ == "__main__":
    main()
