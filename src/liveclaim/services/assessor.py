"""T4 as a service (docs/03-ai.md): reads alerts, writes assessments with a level, citations and an explanation.

A Kafka consumer rather than a call from Spark: an LLM call takes tens of seconds on this CPU and would hold a whole
micro-batch. The alert reaches the dashboard at once, its assessment follows, and Kafka is the queue.

For each alert the nearest precedents give a vote and rules. The level is the higher of T2's and the vote, except
that VI_PHAM needs the vote (a HIGH alert from T2 alone is assessed CAN_CAN_CU), and the articles follow the rules (`liveclaim.t4` has the numbers behind this). That assessment goes out at once. A close
precedent (cosine 0.92: 10.5% of claims, level right 0.89) also gives its wording. Otherwise the LLM writes one
sentence when a moderator asks for it on lc.draft_request (DRAFT_MODE=on_demand, the default since 10/11: the
assessment goes out as `on_request`), or for every alert (DRAFT_MODE=all: `pending`, and a second consumer of
lc.assessment drafts each). Either way the assessment is sent again with the sentence. Drafting every alert tied the
LLM's load to the number of streams and raised claim p95 at 16 streams from 14.8 to 27.3 s; on demand ties it to the
number of moderators, at the cost of a wait of tens of seconds for the sentence after asking. The legal basis therefore never waits on the LLM, which on this laptop took 3-4 cores and tripled claim latency
when it sat in the alert path (docs/05-danh-gia.md §3). The 4B model's sentences are weak (it calls plain claims
"like a medicine"), so the moderator sees the reviewed reason of the closest same-level claim first and the sentence
as an unreviewed draft. Only people create precedents: a decision on lc.review enters the store, and the machine's
own output does not, so an unreviewed call cannot become a standard.

    python -m liveclaim.services.assessor
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict

import requests
from confluent_kafka import Consumer, Producer

from liveclaim.embed import Embedder
from liveclaim.legal import load_chunks
from liveclaim.precedents import PrecedentStore
from liveclaim.t4 import (
    EXAMPLES,
    Precedent,
    articles_of,
    check_reason,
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
DRAFT_MAX_AGE_MS = 15 * 60 * 1000  # past this the moderator has moved on; the template stays
KEEP_ASSESSMENTS = 5000  # assessments remembered for a moderator's request; older ones are assessed again

ASSESSED = ("HIGH", "MEDIUM")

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
    def __init__(self, embed, store, llm, chunks: dict, on_demand: bool = False):
        self.embed = embed
        self.store = store
        self.llm = llm  # (system, user) -> reply dict
        self.chunks = chunks
        self.system = system_prompt(chunks)
        self.on_demand = on_demand
        self.recent: OrderedDict[str, dict] = OrderedDict()  # alert id -> assessment waiting for a request

    def assess(self, alert: dict) -> dict:
        """Level, citations and precedents, without the LLM; `pending` when the wording is still to be drafted."""
        claim = alert["texts"][-1]
        near = self.store.search(self.embed.query(claim), NEIGHBOURS)
        voted, rules = vote(near)
        hit = reusable(near)
        if hit:
            voted, rules = hit.risk, list(hit.rules)
        risk = combine(alert.get("risk"), voted)
        articles = chunk_view(articles_of(rules)[:MAX_ARTICLES], self.chunks)
        waiting = "on_request" if self.on_demand else "pending"
        reason, source = (f'Gần giống tiền lệ đã có: "{hit.text}".', "precedent") if hit else (template_reason(risk, near), waiting)
        reviewed = next((p for p in near if p.why and p.risk == risk), None)
        return {"v": 1, "alert_id": alert["alert_id"], "session_id": alert["session_id"], "risk": risk, "reason": reason,
                "reviewed_reason": reviewed.why if reviewed else None, "reviewed_claim": reviewed.text if reviewed else None,
                "source": source, "t2_risk": alert.get("risk"), "vote_risk": voted, "agree": voted == alert.get("risk"),
                "articles": articles,
                "precedents": [{"text": p.text, "risk": p.risk, "score": round(p.score, 3), "source": p.source}
                               for p in near[:SHOWN]],
                # what the draft is written from, so the drafter needs nothing but this message
                "claim": claim, "aspect": alert.get("aspect"), "product": alert.get("product"),
                "examples": [{"text": p.text, "why": p.why} for p in near if p.why and p.risk == risk][:EXAMPLES],
                "rules": list(rules),
                "emitted_ms": alert.get("emitted_ms"), "assessed_ms": int(time.time() * 1000), "drafted_ms": None}

    def remember(self, assessment: dict) -> None:
        if assessment["source"] in ("pending", "on_request"):
            self.recent[assessment["alert_id"]] = assessment
            while len(self.recent) > KEEP_ASSESSMENTS:
                self.recent.popitem(last=False)

    def on_request(self, request: dict, now_ms: int | None = None) -> dict | None:
        """A moderator asked for the sentence of one alert. The assessment is the one sent, or, after a restart, the
        alert in the request assessed again. The age limit counts from the request."""
        assessment = self.recent.get(request["alert_id"])
        if assessment is None and request.get("alert"):
            assessment = self.assess(request["alert"])
        if assessment is None:
            return None
        out = self.draft(assessment, now_ms, since_ms=request["requested_ms"])
        return {**out, "requested_ms": request["requested_ms"]} if out else None

    def draft(self, assessment: dict, now_ms: int | None = None, since_ms: int | None = None) -> dict | None:
        """The assessment again with the LLM's sentence; None when it needs none. A stale one keeps its template."""
        if assessment.get("source") not in ("pending", "on_request"):
            return None
        now_ms = now_ms or int(time.time() * 1000)
        if now_ms - (since_ms or assessment["assessed_ms"]) > DRAFT_MAX_AGE_MS:
            return {**assessment, "source": "template", "drafted_ms": now_ms}
        risk = assessment["risk"]
        cited = [f"{a['citation']}: {a['text']}" for a in assessment["articles"]]
        near = [Precedent(e["text"], risk, (), why=e["why"]) for e in assessment.get("examples", [])]
        try:
            reason = self.llm(self.system, user_prompt(assessment["claim"], assessment.get("aspect") or "",
                                                       assessment.get("product"), risk, cited, near,
                                                       assessment.get("rules", [])))
            reason = check_reason(reason, assessment["claim"], risk)
            return {**assessment, "reason": reason, "source": "llm", "drafted_ms": int(time.time() * 1000)}
        except (requests.RequestException, ValueError, KeyError) as e:
            print(f"assessor: no LLM explanation: {e!r}", flush=True)
            return {**assessment, "source": "template", "drafted_ms": int(time.time() * 1000)}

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


def draft_loop(assessor: Assessor, kafka: str) -> None:
    """Its own consumer group, on lc.draft_request (on demand) or lc.assessment (every alert): Kafka queues the
    drafts, and a restart resumes them."""
    consumer = Consumer({"bootstrap.servers": kafka, "group.id": "lc-assessor-drafts", "enable.auto.commit": False,
                         "auto.offset.reset": "latest", "max.poll.interval.ms": 900000})
    consumer.subscribe(["lc.draft_request" if assessor.on_demand else "lc.assessment"])
    producer = Producer({"bootstrap.servers": kafka, "enable.idempotence": True})
    while True:
        message = consumer.poll(1.0)
        if message is None or message.error():
            continue
        value = json.loads(message.value())
        out = assessor.on_request(value) if assessor.on_demand else assessor.draft(value)
        if out:
            producer.produce("lc.assessment", key=out["session_id"], value=json.dumps(out, ensure_ascii=False).encode())
            producer.flush(10)
        consumer.commit(message, asynchronous=False)


def main() -> None:
    kafka = os.environ.get("KAFKA", "kafka:9092")
    store = PrecedentStore(os.environ.get("QDRANT_URL", "http://qdrant:6333"))
    store.ensure()
    assessor = Assessor(Embedder(os.environ.get("EMBED_MODEL", "/models/embed/multilingual-e5-small")), store,
                        http_llm(os.environ.get("LLM_URL", "http://llm:8080")), {c.id: c for c in load_chunks()},
                        on_demand=os.environ.get("DRAFT_MODE", "on_demand") == "on_demand")
    threading.Thread(target=review_loop, args=(assessor, kafka), daemon=True).start()
    threading.Thread(target=draft_loop, args=(assessor, kafka), daemon=True).start()
    consumer = Consumer({"bootstrap.servers": kafka, "group.id": "lc-assessor", "enable.auto.commit": False,
                         "auto.offset.reset": "earliest"})
    consumer.subscribe(["lc.alert"])
    producer = Producer({"bootstrap.servers": kafka, "enable.idempotence": True})
    print(f"assessor: ready, drafts {'on demand' if assessor.on_demand else 'for every alert'}", flush=True)
    while True:
        message = consumer.poll(1.0)
        if message is None or message.error():
            continue
        alert = json.loads(message.value())
        if alert.get("kind") in ASSESSED:  # AUDIENCE alerts are viewers' comments: no claim, no legal basis
            out = assessor.assess(alert)
            assessor.remember(out)
            producer.produce("lc.assessment", key=out["session_id"], value=json.dumps(out, ensure_ascii=False).encode())
            producer.flush(10)
        consumer.commit(message, asynchronous=False)


if __name__ == "__main__":
    main()
