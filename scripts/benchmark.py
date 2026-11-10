"""System benchmark (docs/05-danh-gia.md §2): N replayed sessions at their original pace.

    uv run python scripts/benchmark.py --streams 1 2 4 8 16 --minutes 35 --warmup 5 --label embedded

The pipeline and the sessions must be up and staged. For each N the first N staged sessions play together. Every
10 s the run samples the backlog (utterances sent minus transcripts written, a proxy for Kafka lag that also holds
for Spark, which commits no consumer offsets) and CPU and memory of each container. After the replay, latency comes
from timestamps in the messages (docs/04-he-thong.md §1, principle 6), for messages emitted after the warm-up.
Results go to data/benchmark/<label>_<N>.json, one per configuration.
"""

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from confluent_kafka import Consumer, Producer, TopicPartition

from liveclaim.services.drafts import ALERT_JSON, MARK_REQUESTED, draft_request

BOOTSTRAP = "localhost:29092"
STAGING = Path("data/replay/staging")
ARCHIVE = Path("/mnt/d/liveclaim/sessions")
OUT = Path("data/benchmark")
STAGES = {"transcript": ("lc.transcript", "transcribed_ms", "utterance_id"), "claim": ("lc.claim", "claimed_ms", "claim_id"),
          "verdict": ("lc.verdict", "judged_ms", "claim_id"), "alert": ("lc.alert", "created_ms", "alert_id")}


def consumer() -> Consumer:
    return Consumer({"bootstrap.servers": BOOTSTRAP, "group.id": f"bench-{time.time()}", "enable.auto.commit": False,
                     "auto.offset.reset": "earliest"})


def end_offsets(c: Consumer, topic: str) -> int:
    parts = c.list_topics(topic, timeout=10).topics[topic].partitions
    return sum(c.get_watermark_offsets(TopicPartition(topic, p), timeout=5)[1] for p in parts)


def stats() -> dict:
    out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}"],
                         capture_output=True, text=True, check=False).stdout
    rows = {}
    for line in out.splitlines():
        name, cpu, mem = line.split("|")
        if name.startswith("liveclaim-"):
            rows[name.removeprefix("liveclaim-")] = {"cpu": float(cpu.rstrip("%")), "mem": mem.split(" / ")[0]}
    return rows


def sample(stop: threading.Event, base: tuple[int, int], rows: list) -> None:
    c = consumer()
    started = time.time()
    while not stop.wait(10):
        sent = end_offsets(c, "lc.utterance") - base[0]
        done = end_offsets(c, "lc.transcript") - base[1]
        rows.append({"t": round(time.time() - started), "backlog": sent - done, "sent": sent, "stats": stats()})
    c.close()


def psql(query: str) -> str:
    return subprocess.run(["docker", "exec", "liveclaim-postgres", "psql", "-U", "liveclaim", "-d", "liveclaim", "-Atc",
                           query], capture_output=True, text=True, check=False).stdout.strip()


def open_alert(producer: Producer) -> str | None:
    """What a moderator does when opening an alert with DRAFT_MODE=on_demand: asks for the AI reason of the open alert
    with the highest risk, newest first, that has none yet. The id of the alert, or None when there is none."""
    row = psql(f"SELECT {ALERT_JSON}::text FROM alerts a JOIN assessments s USING (alert_id) WHERE s.source = "
               "'on_request' AND a.status = 'open' ORDER BY (a.risk = 'VI_PHAM') DESC, a.created_ms DESC LIMIT 1")
    if not row:
        return None
    now = int(time.time() * 1000)
    request = draft_request(json.loads(row), now)
    producer.produce("lc.draft_request", key=request["session_id"], value=json.dumps(request, ensure_ascii=False))
    producer.flush(10)
    psql(MARK_REQUESTED.replace("%s", str(now), 1).replace("%s", f"'{request['alert_id']}'", 1))
    return request["alert_id"]


def moderate(stop: threading.Event, moderators: int, every_s: float, opened: list) -> None:
    """Moderators opening one alert every `every_s` seconds each."""
    producer = Producer({"bootstrap.servers": BOOTSTRAP})
    while not stop.wait(every_s / moderators):
        alert = open_alert(producer)
        if alert:
            opened.append(alert)


def collect(topic: str, field: str, key: str, floor_ms: int, seconds: float = 25) -> dict:
    c = consumer()
    parts = c.list_topics(topic, timeout=10).topics[topic].partitions
    c.assign([TopicPartition(topic, p) for p in parts])
    rows: dict[str, dict] = {}
    deadline = time.time() + seconds
    while time.time() < deadline:
        m = c.poll(1.0)
        if m is None or m.error():
            continue
        row = json.loads(m.value())
        if row.get("emitted_ms", 0) >= floor_ms:
            rows[row[key]] = row
    c.close()
    lat = np.array([(r[field] - r["emitted_ms"]) / 1000 for r in rows.values() if r.get(field)])
    if not len(lat):
        return {"n": 0}
    return {"n": len(lat), "p50": round(float(np.percentile(lat, 50)), 2), "p95": round(float(np.percentile(lat, 95)), 2),
            "p99": round(float(np.percentile(lat, 99)), 2), "max": round(float(lat.max()), 2)}


def run(n: int, minutes: float, warmup: float, speed: float, from_min: float, label: str, moderators: int = 0,
        open_every: float = 60) -> dict:
    sessions = sorted(d.name for d in STAGING.iterdir() if d.is_dir())[:n]
    if len(sessions) < n:
        raise SystemExit(f"only {len(sessions)} sessions staged")
    c = consumer()
    base = (end_offsets(c, "lc.utterance"), end_offsets(c, "lc.transcript"))
    c.close()
    samples: list[dict] = []
    stop = threading.Event()
    sampler = threading.Thread(target=sample, args=(stop, base, samples))
    sampler.start()
    opened: list[str] = []
    if moderators:
        threading.Thread(target=moderate, args=(stop, moderators, open_every, opened), daemon=True).start()
    started = int(time.time() * 1000)
    cmd = ["uv", "run", "--no-sync", "python", "-m", "liveclaim.replay.engine", *[str(ARCHIVE / s) for s in sessions],
           "--speed", str(speed), "--stagger", "1", "--from-min", str(from_min), "--minutes", str(minutes)]
    subprocess.run(cmd, check=True, capture_output=True)
    time.sleep(30)  # let the last utterances through
    stop.set()
    sampler.join()
    floor = started + int(warmup * 60_000 / speed)
    result = {"streams": n, "speed": speed, "minutes": minutes, "warmup": warmup, "label": label, "sessions": sessions,
              "moderators": moderators, "open_every_s": open_every, "drafts_requested": len(opened),
              "latency": {name: collect(*spec, floor) for name, spec in STAGES.items()}, "samples": samples}
    tail = [s["backlog"] for s in samples[-6:]]
    result["backlog_end"] = tail[-1] if tail else None
    result["backlog_max"] = max((s["backlog"] for s in samples), default=None)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{label}_{n}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--streams", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--minutes", type=float, default=35)
    ap.add_argument("--warmup", type=float, default=5)
    ap.add_argument("--speed", type=float, default=1)
    ap.add_argument("--from-min", type=float, default=0)
    ap.add_argument("--label", default="embedded")
    ap.add_argument("--moderators", type=int, default=0, help="simulated moderators asking for AI reasons")
    ap.add_argument("--open-every", type=float, default=60, help="seconds between alerts one moderator opens")
    args = ap.parse_args()
    for n in args.streams:
        r = run(n, args.minutes, args.warmup, args.speed, args.from_min, args.label, args.moderators, args.open_every)
        lat = r["latency"]
        print(f"N={n}: claim p95 {lat['claim'].get('p95')} s, verdict p95 {lat['verdict'].get('p95')} s, "
              f"backlog max {r['backlog_max']}, end {r['backlog_end']}, claims {lat['claim'].get('n')}", flush=True)


if __name__ == "__main__":
    main()
