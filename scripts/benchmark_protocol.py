"""The benchmark protocol of docs/05-danh-gia.md §2, unattended and inside a time window.

    setsid nohup uv run python scripts/benchmark_protocol.py --start 00:00 --deadline 07:45 \\
        > data/benchmark/protocol.log 2>&1 &

For each repetition and each N: a clean slate (checkpoints, serving tables, assessor offsets), the pipeline
(`q0 q1 q23`), a short warm replay, then `scripts/benchmark.py` with a 5-minute warm-up and 30 measured minutes.
Without the LLM first; then the LLM runs at the given N. A run whose result file exists is skipped, so after a crash
the same command picks up where it stopped; a run that cannot end before the deadline is not started. At the end the
stack is stopped, so the machine is free when the user needs it.

Per run it also keeps the micro-batch progress of every query (`progress_<label>_<N>.jsonl`) and, with the LLM,
the legal-basis and draft latency from PostgreSQL (`<label>_<N>_assessments.json`). With DRAFT_MODE=on_demand (the
assessor's default since 10/11) the LLM runs have simulated moderators asking for drafts (`--llm-moderators`), and
the draft latency counts from the request.
"""

import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path

OUT = Path("data/benchmark")
COMPOSE = ["docker", "compose", "-f", "infra/docker-compose.yml", "--profile", "core", "--profile", "ai",
           "--profile", "serve"]
CHECKPOINTS = ["q1_transcribe", "q2_products", "q3_alerts", "q23_flow"]
SUBMIT = ["/opt/spark/bin/spark-submit", "--master", "spark://spark-master:7077", "--conf", "spark.scheduler.mode=FAIR",
          "--py-files", "/opt/liveclaim/apps/q0_ingest.py", "/opt/liveclaim/apps/pipeline.py", "q0", "q1", "q23"]
WARM = ["/mnt/d/liveclaim/sessions/CH40_20261011T125002Z", "/mnt/d/liveclaim/sessions/CH67_20261011T141438Z"]
OVERHEAD_MIN = 6  # reset, start, warm replay, drain


def log(text: str) -> None:
    print(f"{dt.datetime.now():%H:%M:%S} {text}", flush=True)


def sh(*cmd: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), check=check, capture_output=True, text=True)


def psql(query: str) -> str:
    return sh("docker", "exec", "liveclaim-postgres", "psql", "-U", "liveclaim", "-d", "liveclaim", "-Atc", query).stdout


def at(clock: str) -> dt.datetime:
    """The next time the wall clock reads HH:MM."""
    hour, minute = map(int, clock.split(":"))
    now = dt.datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return target if target > now else target + dt.timedelta(days=1)


def reset() -> None:
    sh("docker", "exec", "liveclaim-spark-master", "pkill", "-f", "pipeline.py")
    sh("docker", "restart", "liveclaim-spark-master", "liveclaim-spark-worker")
    sh("docker", "run", "--rm", "--network", "liveclaim_default", "-e", "HADOOP_USER_NAME=root", "apache/hadoop:3.4.1",
       "hdfs", "dfs", "-fs", "hdfs://namenode:8020", "-rm", "-r", "-f", "-skipTrash",
       *[f"/liveclaim/_checkpoints/{c}" for c in CHECKPOINTS])
    psql("TRUNCATE claims, alerts, assessments, keyframes, sessions")
    sh("docker", "stop", "liveclaim-assessor")
    for group in ("lc-assessor", "lc-assessor-drafts"):
        sh("docker", "exec", "liveclaim-kafka", "/opt/kafka/bin/kafka-consumer-groups.sh", "--bootstrap-server",
           "localhost:9092", "--group", group, "--reset-offsets", "--to-latest", "--all-topics", "--execute")
    sh("docker", "start", "liveclaim-assessor")


def run(label: str, n: int, minutes: float, warmup: float, moderators: int = 0, open_every: float = 60) -> None:
    reset()
    time.sleep(10)
    sh("docker", "exec", "liveclaim-spark-master", "rm", "-f", "/tmp/progress.jsonl")
    subprocess.Popen(["docker", "exec", "-e", "PROGRESS_LOG=/tmp/progress.jsonl", "liveclaim-spark-master", *SUBMIT],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    time.sleep(90)
    sh("uv", "run", "--no-sync", "python", "-m", "liveclaim.replay.engine", *WARM, "--speed", "4", "--from-min", "30",
       "--minutes", "2")
    time.sleep(45)
    sh("docker", "exec", "liveclaim-spark-master", "rm", "-f", "/tmp/progress.jsonl")
    started = int(time.time() * 1000)
    done = sh("uv", "run", "--no-sync", "python", "scripts/benchmark.py", "--streams", str(n), "--minutes",
              str(minutes), "--warmup", str(warmup), "--label", label, "--moderators", str(moderators),
              "--open-every", str(open_every))
    log((done.stdout.strip().splitlines() or [done.stderr.strip()[-300:]])[-1])
    sh("docker", "cp", "liveclaim-spark-master:/tmp/progress.jsonl", str(OUT / f"progress_{label}_{n}.jsonl"))
    if "llm" in label:
        for _ in range(60):  # drafts still queued, up to 10 minutes
            if psql("SELECT COUNT(*) FROM assessments WHERE source = 'pending'").strip() == "0":
                break
            time.sleep(10)
    floor = started + int(warmup * 60_000)
    rows = psql(f"SELECT source, assessed_ms - emitted_ms, drafted_ms - emitted_ms, drafted_ms - requested_ms "
                f"FROM assessments WHERE emitted_ms >= {floor}")
    (OUT / f"{label}_{n}_assessments.json").write_text(json.dumps(
        [{"source": s, "legal_basis_ms": int(a) if a else None, "draft_ms": int(d) if d else None,
          "draft_after_request_ms": int(r) if r else None}
         for s, a, d, r in (line.split("|") for line in rows.splitlines() if line)]), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", help="wait until this HH:MM")
    ap.add_argument("--deadline", required=True, help="start no run that would end after this HH:MM")
    ap.add_argument("--streams", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--llm-streams", nargs="*", type=int, default=[8])
    ap.add_argument("--llm-label", default="protocol_llm_r1")
    ap.add_argument("--llm-moderators", type=int, default=1, help="0 for DRAFT_MODE=all")
    ap.add_argument("--llm-open-every", type=float, default=60, help="seconds between alerts a moderator opens")
    ap.add_argument("--llm-cpus", type=float, help="hard CPU cap on the llm container (docker update --cpus)")
    ap.add_argument("--minutes", type=float, default=35)
    ap.add_argument("--warmup", type=float, default=5)
    args = ap.parse_args()
    if args.start:
        start = at(args.start)
        log(f"waiting until {start:%d/%m %H:%M}")
        time.sleep(max(0.0, (start - dt.datetime.now()).total_seconds()))
    deadline = at(args.deadline)
    log(f"deadline {deadline:%d/%m %H:%M}")
    plan = [(f"protocol_r{r}", n) for r in range(1, args.reps + 1) for n in args.streams]
    plan += [(args.llm_label, n) for n in args.llm_streams]
    sh("docker", "stop", "liveclaim-llm", "liveclaim-claims")
    sh(*COMPOSE, "up", "-d")
    time.sleep(60)
    llm_up = False
    for label, n in plan:
        if (OUT / f"{label}_{n}.json").exists():
            log(f"{label} N={n} done before, skipped")
            continue
        if dt.datetime.now() + dt.timedelta(minutes=args.minutes + OVERHEAD_MIN + (10 if "llm" in label else 0)) > deadline:
            log(f"{label} N={n} would end after the deadline; stopping")
            break
        if "llm" in label and not llm_up:
            sh(*COMPOSE, "--profile", "llm", "up", "-d", "llm")
            if args.llm_cpus:
                log(sh("docker", "update", "--cpus", str(args.llm_cpus), "liveclaim-llm").stderr.strip()
                    or f"llm capped at {args.llm_cpus} CPUs")
            time.sleep(60)
            llm_up = True
        log(f"{label} N={n} starting")
        run(label, n, args.minutes, args.warmup, args.llm_moderators if "llm" in label else 0,
            args.llm_open_every if "llm" in label else 60)
    sh("docker", "exec", "liveclaim-spark-master", "pkill", "-f", "pipeline.py")
    sh(*COMPOSE, "--profile", "llm", "stop")
    log("stack stopped")


if __name__ == "__main__":
    main()
