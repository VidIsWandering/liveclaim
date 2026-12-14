"""Bronze writes against alert latency (docs/05-danh-gia.md §2): the same protocol run as scripts/benchmark_protocol.py
at one N, with Q0's trigger changed or Q0 left out, so the cost of bronze writes is measured on purpose.

    uv run python scripts/q0_trigger_bench.py --deadline 06:00 --streams 16 --variants q0_120s noq0

Variants: `q0_<S>s` runs `q0 q1 q23` with Q0_TRIGGER="<S> seconds"; `noq0` runs `q1 q23`; `served` runs the
deployed pipeline with T2 Served (T2_MODE=served on the Spark containers, the `claims` service up; docs/05 §3),
alone in its invocation. Result files are `<prefix>_<variant>_<N>.json` (plus progress, as benchmark_protocol.py
writes them); a run whose result exists is skipped. The defaults (Q0 every 30 s, T2 Embedded) are the protocol's own
repetitions (protocol_r*_<N>.json). The stack is stopped at the end, and Spark is put back to Embedded.

    uv run python scripts/q0_trigger_bench.py --deadline 08:00 --streams 16 8 --variants served --prefix es
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import time

from benchmark_protocol import COMPOSE, OUT, SUBMIT, WARM, at, log, reset, sh

OVERHEAD_MIN = 6


def submit_for(variant: str) -> tuple[list[str], list[str]]:
    """(docker exec -e options, spark-submit command) for a variant."""
    if variant == "noq0":
        return [], [*SUBMIT[:-3], "q1", "q23"]
    if variant == "served":
        return [], SUBMIT
    seconds = int(variant.removeprefix("q0_").removesuffix("s"))
    return ["-e", f"Q0_TRIGGER={seconds} seconds"], SUBMIT


def run(variant: str, n: int, minutes: float, warmup: float, prefix: str) -> None:
    label = f"{prefix}_{variant}"
    env, submit = submit_for(variant)
    reset()
    time.sleep(10)
    sh("docker", "exec", "liveclaim-spark-master", "rm", "-f", "/tmp/progress.jsonl")
    subprocess.Popen(["docker", "exec", "-e", "PROGRESS_LOG=/tmp/progress.jsonl", *env, "liveclaim-spark-master",
                      *submit], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    time.sleep(90)
    sh("uv", "run", "--no-sync", "python", "-m", "liveclaim.replay.engine", *WARM, "--speed", "4", "--from-min", "30",
       "--minutes", "2")
    time.sleep(45)
    sh("docker", "exec", "liveclaim-spark-master", "rm", "-f", "/tmp/progress.jsonl")
    done = sh("uv", "run", "--no-sync", "python", "scripts/benchmark.py", "--streams", str(n), "--minutes",
              str(minutes), "--warmup", str(warmup), "--label", label, "--moderators", "0")
    log((done.stdout.strip().splitlines() or [done.stderr.strip()[-300:]])[-1])
    sh("docker", "cp", "liveclaim-spark-master:/tmp/progress.jsonl", str(OUT / f"progress_{label}_{n}.jsonl"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deadline", required=True, help="start no run that would end after this HH:MM")
    ap.add_argument("--streams", nargs="+", type=int, default=[16])
    ap.add_argument("--variants", nargs="+", default=["q0_120s", "noq0"])
    ap.add_argument("--minutes", type=float, default=35)
    ap.add_argument("--warmup", type=float, default=5)
    ap.add_argument("--prefix", default="q0exp")
    args = ap.parse_args()
    for v in args.variants:
        submit_for(v)  # fail early on a malformed variant
    served = "served" in args.variants
    if served and len(args.variants) > 1:
        raise SystemExit("served runs alone: its Spark containers are recreated with T2_MODE=served")
    deadline = at(args.deadline)
    log(f"deadline {deadline:%d/%m %H:%M}")
    sh("docker", "stop", "liveclaim-llm", "liveclaim-claims")
    if served:
        subprocess.run([*COMPOSE, "--profile", "served", "up", "-d"], check=False, env=os.environ | {"T2_MODE": "served"},
                       capture_output=True, text=True)
        log("Spark recreated with T2_MODE=served, claims service up")
    else:
        sh(*COMPOSE, "up", "-d")
    time.sleep(60)
    for n in args.streams:
        for v in args.variants:
            if (OUT / f"{args.prefix}_{v}_{n}.json").exists():
                log(f"{v} N={n} done before, skipped")
                continue
            if dt.datetime.now() + dt.timedelta(minutes=args.minutes + OVERHEAD_MIN) > deadline:
                log(f"{v} N={n} would end after the deadline; stopping")
                break
            log(f"{v} N={n} starting")
            run(v, n, args.minutes, args.warmup, args.prefix)
    sh("docker", "exec", "liveclaim-spark-master", "pkill", "-f", "pipeline.py")
    if served:
        subprocess.run([*COMPOSE, "up", "-d"], check=False, env=os.environ | {"T2_MODE": "embedded"},
                       capture_output=True, text=True)
        sh("docker", "stop", "liveclaim-claims")
        log("Spark put back to T2_MODE=embedded")
    sh(*COMPOSE, "stop")
    log("stack stopped")


if __name__ == "__main__":
    main()
