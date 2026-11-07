"""Replay recorded sessions into Kafka at their original pace, N sessions at once (docs/04-he-thong.md
§1, principle 3: live and replay produce the same messages). Media must be staged first
(`liveclaim.replay.stage`).

    uv run python -m liveclaim.replay.engine /mnt/d/liveclaim/sessions/CH40_... [...] \
        --speed 1 --stagger 5 --from-min 10 --minutes 5

Each session starts `--stagger` seconds after the previous one; `--speed 4` plays four times
faster. Every message gets "emitted_ms" (wall clock) when it is sent, so downstream records can
measure latency from data alone (principle 6).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic

from liveclaim.replay.timeline import DERIVED_TOPICS, TOPICS, Message, build_timeline

PARTITIONS = 16  # up to 16 concurrent replayed sessions (docs/00-tong-quan.md)


def ensure_topics(bootstrap: str, partitions: int = PARTITIONS) -> None:
    """Every topic, replicated on up to three brokers (docs/04-he-thong.md §10: the factor follows the cluster)."""
    admin = AdminClient({"bootstrap.servers": bootstrap})
    meta = admin.list_topics(timeout=10)
    replicas = min(3, len(meta.brokers))
    new = [NewTopic(t, num_partitions=partitions, replication_factor=replicas) for t in (*TOPICS, *DERIVED_TOPICS)
           if t not in meta.topics]
    for topic, future in admin.create_topics(new).items() if new else []:
        future.result()
        print(f"created topic {topic} with {replicas} replicas")


async def play(producer: Producer, messages: list[Message], t0: float, speed: float, offset_ms: int) -> int:
    """Send one session's messages, each at t0 + (session time - offset) / speed (wall clock, seconds)."""
    for m in messages:
        due = t0 + (m.t_ms - offset_ms) / 1000 / speed
        delay = due - time.time()
        if delay > 0:
            await asyncio.sleep(delay)
        payload = {**m.payload, "emitted_ms": int(time.time() * 1000)}
        producer.produce(m.topic, key=m.key, value=json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        producer.poll(0)
    return len(messages)


async def replay(sessions: list[Path], bootstrap: str, speed: float, stagger_s: float,
                 from_ms: int, until_ms: int | None) -> None:
    ensure_topics(bootstrap)
    producer = Producer({"bootstrap.servers": bootstrap, "linger.ms": 5, "enable.idempotence": True})
    timelines = [build_timeline(s, from_ms, until_ms) for s in sessions]
    start = time.time() + 1
    sent = await asyncio.gather(*(play(producer, msgs, start + i * stagger_s, speed, from_ms)
                                  for i, msgs in enumerate(timelines)))
    producer.flush(30)
    for session, n in zip(sessions, sent, strict=True):
        print(f"{session.name}: {n} messages")
    print(f"replayed {len(sessions)} session(s) in {time.time() - start:.0f} s at x{speed}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sessions", nargs="*", type=Path)
    ap.add_argument("--bootstrap", default="localhost:29092")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--stagger", type=float, default=0.0, help="seconds between session starts")
    ap.add_argument("--from-min", type=float, default=0.0, help="start this many minutes into each session")
    ap.add_argument("--minutes", type=float, default=None, help="replay this many minutes of each session")
    ap.add_argument("--topics-only", action="store_true", help="create the topics and exit")
    args = ap.parse_args()
    if args.topics_only:
        ensure_topics(args.bootstrap)
        return
    from_ms = int(args.from_min * 60_000)
    until_ms = from_ms + int(args.minutes * 60_000) if args.minutes else None
    asyncio.run(replay(args.sessions, args.bootstrap, args.speed, args.stagger, from_ms, until_ms))


if __name__ == "__main__":
    main()
