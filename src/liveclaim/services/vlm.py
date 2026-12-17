"""T3's served half: a VLM names the product where the tracker is unsure (docs/models.md T3).

    python -m liveclaim.services.vlm          (compose profile llm, beside the LLM it calls)

Q23 asks on lc.vision_request when, on an utterance that holds a claim and has no pinned card, the tracker's top
belief is below `liveclaim.t3.ASK_BELOW`, at most once per `ASK_EVERY_MS` of session time per session. This
consumer takes the keyframe at the end of that utterance (the sink's keyframes table; the image itself on HDFS),
the last three utterances and the catalog, and asks Qwen3-VL for a code or NONE with the prompt that was measured
(scripts/t3_vlm.py). The answer goes to lc.vision: Q23 reads it as evidence for the tracker, so the utterances
after it follow it, and the sink stores it beside the claims and alerts of the utterance asked about.

Kafka is the queue, as for the T4 drafts, and the one LLM slot serves both. A call takes about a minute on this
CPU, so a request that waited longer than MAX_AGE_S is answered `stale` without a call: the seller has moved on,
and serving it would only push the next ones further back. Every request gets one message on lc.vision, so the
number of calls and drops comes from the data.
"""

from __future__ import annotations

import base64
import json
import os
import time
from urllib.parse import urlparse

import requests

from liveclaim.text import product_text

NONE = "NONE"
MAX_AGE_S = float(os.environ.get("VLM_MAX_AGE_S", "90"))
SYSTEM = ("Bạn xem một khung hình livestream bán mỹ phẩm và lời người bán vừa nói. Hãy chọn sản phẩm mà người bán "
          "đang giới thiệu, trong danh mục cho sẵn. Dựa vào chữ trên bao bì sản phẩm người bán đang cầm hoặc chỉ vào, "
          "và vào lời nói. Nếu sản phẩm đang giới thiệu không có trong danh mục, hoặc không xác định được, trả lời NONE.")


def catalog_lines(codes: list[str], names: list[str]) -> list[tuple[str, str]]:
    return [(c, product_text(n)[:90]) for c, n in zip(codes, names, strict=True)]


def request_body(image: bytes, speech: list[str], catalog: list[tuple[str, str]]) -> dict:
    """The chat request: the keyframe at full size (package text tells products apart), what the seller said, the
    catalog, and a JSON schema whose enum is the catalog's codes and NONE."""
    listing = "\n".join(f"{c}: {n}" for c, n in catalog)
    codes = [c for c, _ in catalog] + [NONE]
    data = base64.b64encode(image).decode()
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
        {"type": "text", "text": f"Lời người bán: \"{' / '.join(speech)}\"\n\nDanh mục:\n{listing}\n\nSản phẩm đang "
                                 "được giới thiệu là mã nào?"}]}],
            "temperature": 0, "max_tokens": 20,
            "response_format": {"type": "json_schema", "json_schema": {"name": "product", "schema": {
                "type": "object", "required": ["product"], "additionalProperties": False,
                "properties": {"product": {"type": "string", "enum": codes}}}}}}


def parse_answer(content: str, codes: list[str]) -> str:
    product = json.loads(content)["product"]
    return product if product in codes else NONE


def answer(request: dict, status: str, product: str | None = None, started: float | None = None) -> dict:
    """The lc.vision message for one request; Q23 reads `kind` and `product`, the sink `utterance_id`."""
    now = time.time()
    return {"v": 1, "kind": "vision", "session_id": request["session_id"], "utterance_id": request["utterance_id"],
            "t_ms": request["t_ms"], "end_ms": request["end_ms"], "product": product, "status": status,
            "tracker": request.get("tracker"), "confidence": request.get("confidence"),
            "emitted_ms": request["emitted_ms"], "asked_ms": request["asked_ms"], "answered_ms": int(now * 1000),
            "seconds": round(now - started, 1) if started else None}


class Reader:
    """Keyframes and catalogs of the serving side: the frame's path from PostgreSQL, the bytes from HDFS."""

    def __init__(self, db, webhdfs: str):
        self.db = db
        self.webhdfs = webhdfs
        self.catalogs: dict[str, list[tuple[str, str]]] = {}

    def hdfs(self, path: str) -> bytes | None:
        res = requests.get(f"{self.webhdfs}/webhdfs/v1{path}?op=OPEN&user.name=root", timeout=30)
        return res.content if res.status_code == 200 else None

    def frame(self, session_id: str, t_ms: int) -> bytes | None:
        row = self.db.execute("SELECT image_path FROM keyframes WHERE session_id = %s AND t_ms <= %s "
                              "ORDER BY t_ms DESC LIMIT 1", (session_id, t_ms)).fetchone()
        self.db.commit()
        return self.hdfs(urlparse(row[0]).path) if row else None

    def catalog(self, session_id: str) -> list[tuple[str, str]]:
        if session_id not in self.catalogs:
            data = self.hdfs(f"/liveclaim/raw/{session_id}/catalog.json")
            products = json.loads(data)["products"] if data else []
            self.catalogs[session_id] = catalog_lines([p["code"] for p in products],
                                                      [p.get("name") or "" for p in products])
        return self.catalogs[session_id]


def handle(request: dict, reader: Reader, ask, now_ms: int | None = None) -> dict:
    """One request to one answer; `ask(body) -> content` is the LLM call."""
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    if now_ms - request["asked_ms"] > MAX_AGE_S * 1000:
        return answer(request, "stale")
    catalog = reader.catalog(request["session_id"])
    image = reader.frame(request["session_id"], request["end_ms"])
    if not catalog or image is None:
        return answer(request, "no_input")
    started = time.time()
    try:
        product = parse_answer(ask(request_body(image, request["speech"], catalog)), [c for c, _ in catalog])
    except (requests.RequestException, ValueError, KeyError) as e:
        print(f"vlm: {e!r}", flush=True)
        return answer(request, "error", started=started)
    return answer(request, "answered", product, started)


def http_ask(url: str):
    def ask(body: dict) -> str:
        res = requests.post(f"{url}/v1/chat/completions", json=body, timeout=600)
        res.raise_for_status()
        return res.json()["choices"][0]["message"]["content"]
    return ask


def main() -> None:
    import psycopg
    from confluent_kafka import Consumer, Producer

    kafka = os.environ.get("KAFKA", "kafka:9092")
    ask = http_ask(os.environ.get("LLM_URL", "http://llm:8080"))
    while True:  # the stack starts in any order
        try:
            with psycopg.connect(os.environ["DATABASE_URL"]) as db:
                reader = Reader(db, os.environ.get("WEBHDFS_URL", "http://namenode:9870"))
                consumer = Consumer({"bootstrap.servers": kafka, "group.id": "lc-vlm", "enable.auto.commit": False,
                                     "auto.offset.reset": "latest", "max.poll.interval.ms": 900000})
                producer = Producer({"bootstrap.servers": kafka, "enable.idempotence": True})
                try:
                    consumer.subscribe(["lc.vision_request"])
                    print("vlm: ready", flush=True)
                    while True:
                        message = consumer.poll(1.0)
                        if message is None or message.error():
                            continue
                        out = handle(json.loads(message.value()), reader, ask)
                        producer.produce("lc.vision", key=out["session_id"],
                                         value=json.dumps(out, ensure_ascii=False).encode())
                        producer.flush(10)
                        consumer.commit(message, asynchronous=False)
                finally:
                    consumer.close()
        except (psycopg.OperationalError, OSError) as e:
            print(f"vlm: {e!r}, retrying", flush=True)
            time.sleep(3)


if __name__ == "__main__":
    main()
