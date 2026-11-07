"""Failure scenarios (docs/05-danh-gia.md §4): no claim lost, none duplicated, and how long recovery takes.

    docker compose -f infra/docker-compose.yml -f infra/docker-compose.cluster.yml ... up -d   # three brokers, two workers
    uv run python scripts/failure_test.py --scenarios baseline broker worker asr driver

Each scenario replays the same sessions; one component fails a minute in and comes back a minute later (driver:
the Spark application is killed and submitted again, resuming from its checkpoints). Inference
is deterministic, so the claims of a run can be compared one by one with the baseline's by claim id. A claim
missing from the run is lost; a message repeated on the topic is a duplicate, which readers absorb by upserting.
Results go to data/benchmark/failure_<scenario>.json.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from confluent_kafka import Consumer, TopicPartition

BOOTSTRAP = "localhost:29092,localhost:29093,localhost:29094"
ARCHIVE = Path("/mnt/d/liveclaim/sessions")
STAGING = Path("data/replay/staging")
OUT = Path("data/benchmark")
FAULTS = {"baseline": None, "broker": ("stop", "liveclaim-kafka-2"), "worker": ("kill", "liveclaim-spark-worker-2"),
          "asr": ("restart", "liveclaim-asr"), "driver": ("crash", "liveclaim-spark-master")}
# The application the driver scenario starts again after killing it: it resumes from its checkpoints.
SUBMIT = ["/opt/spark/bin/spark-submit", "--master", "spark://spark-master:7077", "--conf", "spark.scheduler.mode=FAIR",
          "--py-files", "/opt/liveclaim/apps/q0_ingest.py", "/opt/liveclaim/apps/pipeline.py"]


def verdicts(since_ms: int, quiet_s: float = 60) -> list[dict]:
    """Every lc.verdict message emitted after since_ms, read until the topic stays quiet."""
    c = Consumer({"bootstrap.servers": BOOTSTRAP, "group.id": f"failure-{time.time()}", "enable.auto.commit": False,
                  "auto.offset.reset": "earliest"})
    parts = c.list_topics("lc.verdict", timeout=10).topics["lc.verdict"].partitions
    c.assign([TopicPartition("lc.verdict", p) for p in parts])
    rows, last = [], time.time()
    while time.time() - last < quiet_s:
        m = c.poll(1.0)
        if m is None or m.error():
            continue
        row = json.loads(m.value())
        if row["emitted_ms"] >= since_ms:
            rows.append(row)
            last = time.time()
    c.close()
    return rows


def run(name: str, sessions: list[str], minutes: float, speed: float, at_s: float, outage_s: float,
        queries: list[str]) -> dict:
    started = int(time.time() * 1000)
    replay = subprocess.Popen(["uv", "run", "--no-sync", "python", "-m", "liveclaim.replay.engine",
                               *[str(ARCHIVE / s) for s in sessions], "--bootstrap", BOOTSTRAP, "--speed", str(speed),
                               "--minutes", str(minutes)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    fault = FAULTS[name]
    events = {}
    if fault:
        time.sleep(at_s)
        action, container = fault
        events["fault_ms"] = int(time.time() * 1000)
        if action == "restart":
            subprocess.run(["docker", "restart", container], check=True, capture_output=True)
        elif action == "crash":  # the driver dies mid-batch; the batch is replayed from the checkpoint
            subprocess.run(["docker", "exec", container, "pkill", "-9", "-f", "pipeline.py"], check=True)
            time.sleep(outage_s)
            subprocess.Popen(["docker", "exec", container, *SUBMIT, *queries], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        else:
            subprocess.run(["docker", action, container], check=True, capture_output=True)
            time.sleep(outage_s)
            subprocess.run(["docker", "start", container], check=True, capture_output=True)
        events["restored_ms"] = int(time.time() * 1000)
    replay.wait()
    rows = verdicts(started)
    ids = [r["claim_id"] for r in rows]
    lat = np.array([(r["judged_ms"] - r["emitted_ms"]) / 1000 for r in rows]) if rows else np.zeros(1)
    result = {"scenario": name, "sessions": sessions, "minutes": minutes, "speed": speed, **events,
              "messages": len(ids), "claims": sorted(set(ids)), "duplicates": len(ids) - len(set(ids)),
              "p95_s": round(float(np.percentile(lat, 95)), 2), "max_s": round(float(lat.max()), 2)}
    if fault:
        after = [(r["judged_ms"] - r["emitted_ms"]) / 1000 for r in rows if r["emitted_ms"] >= events["fault_ms"]]
        result["p95_after_fault_s"] = round(float(np.percentile(after, 95)), 2) if after else None
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"failure_{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenarios", nargs="+", default=list(FAULTS))
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=6)
    ap.add_argument("--speed", type=float, default=2)
    ap.add_argument("--at", type=float, default=60)
    ap.add_argument("--outage", type=float, default=60)
    ap.add_argument("--queries", nargs="+", default=["q1", "q23"], help="what the driver scenario restarts")
    args = ap.parse_args()
    sessions = sorted(d.name for d in STAGING.iterdir() if d.is_dir())[:args.streams]
    base = None
    for name in args.scenarios:
        r = run(name, sessions, args.minutes, args.speed, args.at, args.outage, args.queries)
        if name == "baseline":
            base = set(r["claims"])
        elif base is None:
            base_file = OUT / "failure_baseline.json"
            base = set(json.loads(base_file.read_text(encoding="utf-8"))["claims"]) if base_file.exists() else None
        lost = len(base - set(r["claims"])) if base is not None else None
        extra = len(set(r["claims"]) - base) if base is not None else None
        print(f"{name}: {len(r['claims'])} claims, lost {lost}, new {extra}, duplicate messages {r['duplicates']}, "
              f"p95 {r['p95_s']} s, max {r['max_s']} s, p95 after the fault {r.get('p95_after_fault_s')}", flush=True)


if __name__ == "__main__":
    main()
