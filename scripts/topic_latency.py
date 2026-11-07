"""Latency of a derived Kafka topic from data alone (docs/04-he-thong.md §1, principle 6).

    uv run python scripts/topic_latency.py lc.transcript transcribed_ms [--seconds 20] [--since-min 15]

Reads the topic from the start, keeps messages newer than --since-min, upserts by "--key" so that a
replayed batch counts once, and prints percentiles of field - emitted_ms.
"""

import argparse
import json
import time

import numpy as np
from confluent_kafka import Consumer, TopicPartition


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("topic")
    ap.add_argument("field")
    ap.add_argument("--key", default="utterance_id")
    ap.add_argument("--bootstrap", default="localhost:29092")
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--since-min", type=float, default=30)
    args = ap.parse_args()
    consumer = Consumer({"bootstrap.servers": args.bootstrap, "group.id": f"latency-{time.time()}",
                         "enable.auto.commit": False, "auto.offset.reset": "earliest"})
    meta = consumer.list_topics(args.topic, timeout=10).topics[args.topic]
    consumer.assign([TopicPartition(args.topic, p) for p in meta.partitions])
    floor = int((time.time() - args.since_min * 60) * 1000)
    rows: dict[str, dict] = {}
    total = 0
    deadline = time.time() + args.seconds
    while time.time() < deadline:
        msg = consumer.poll(1.0)
        if msg is None or msg.error():
            continue
        total += 1
        row = json.loads(msg.value())
        if row.get("emitted_ms", 0) >= floor:
            rows[row[args.key]] = row
    consumer.close()
    lat = np.array([(r[args.field] - r["emitted_ms"]) / 1000 for r in rows.values() if r.get(args.field)])
    if not len(lat):
        print(f"{args.topic}: {total} messages read, none in the window")
        return
    sessions = {r["session_id"] for r in rows.values()}
    errors = sum(1 for r in rows.values() if r.get("asr_error"))
    print(f"{args.topic}: {len(rows)} distinct of {total} read, {len(sessions)} sessions, {errors} errors; "
          f"{args.field} - emitted_ms p50 {np.percentile(lat, 50):.2f} s, p95 {np.percentile(lat, 95):.2f} s, "
          f"max {lat.max():.2f} s")


if __name__ == "__main__":
    main()
