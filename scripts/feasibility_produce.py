"""Produce the events of one recorded session into Kafka for the Spark + Delta feasibility check
(infra/spark/apps/feasibility_delta.py). Message ids are stable (session id + line number), so a
message produced twice is the same message.

    uv run --with confluent-kafka python scripts/feasibility_produce.py \
        /mnt/d/liveclaim/sessions/CH40_... --start 0 --count 3000
"""

import argparse
import gzip
import json
from pathlib import Path

from confluent_kafka import Producer

TOPIC = "lc.feasibility"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session", type=Path)
    ap.add_argument("--start", type=int, default=0, help="first event line to send")
    ap.add_argument("--count", type=int, default=None, help="number of events to send (default: all)")
    ap.add_argument("--bootstrap", default="localhost:29092")
    args = ap.parse_args()

    producer = Producer({"bootstrap.servers": args.bootstrap, "linger.ms": 20, "enable.idempotence": True})
    sid = args.session.name
    sent = 0
    with gzip.open(args.session / "events.jsonl.gz", "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < args.start:
                continue
            if args.count is not None and sent >= args.count:
                break
            rec = json.loads(line)
            data = rec.get("data") or {}
            msg = {"msg_id": f"{sid}:{i}", "session_id": sid, "recv_ms": rec["recv_ms"], "method": rec["method"],
                   "content": data.get("content") if rec["method"] == "WebcastChatMessage" else None}
            producer.produce(TOPIC, key=sid, value=json.dumps(msg, ensure_ascii=False).encode("utf-8"))
            producer.poll(0)
            sent += 1
    producer.flush(30)
    print(f"sent {sent} events from {sid} (lines {args.start}..{args.start + sent - 1})")


if __name__ == "__main__":
    main()
