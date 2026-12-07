"""Lean stack check of T5 inside Q23: does the Embedded intent classifier run in the Spark worker, and does it give
the labels it gives offline?

    setsid nohup uv run python scripts/t5_stack_check.py > data/benchmark/t5_stack.log 2>&1 &

Brings up the core profile only (Kafka, HDFS, Spark), creates the topics, clears Q23's checkpoint, runs `pipeline.py
q23` alone, and replays a few minutes of one session. Without Q1 there are no transcripts, so T3 follows the pinned
cards only; that is enough here, because what is checked is the classifier, not the products. Every signal on
lc.signal is then compared with `shared_classifier(models/t5)` run offline on the same masked text, and with the
rules alone (`intent_of`), to show which of the two produced it. The result goes to data/benchmark/t5_stack_<label>.json.
Whatever happens, the pipeline is stopped and the core containers are stopped at the end, within a hard time limit,
so nothing heavy is left running unattended (docs/04-he-thong.md §9).
"""

import argparse
import collections
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from benchmark_protocol import OUT, log, sh

from liveclaim.t5 import intent_of, mask_mentions, shared_classifier

COMPOSE = ["docker", "compose", "-f", "infra/docker-compose.yml", "--profile", "core"]
SUBMIT = ["/opt/spark/bin/spark-submit", "--master", "spark://spark-master:7077", "--conf", "spark.scheduler.mode=FAIR",
          "--py-files", "/opt/liveclaim/apps/q0_ingest.py", "/opt/liveclaim/apps/pipeline.py", "q23"]
SESSION = "/mnt/d/liveclaim/sessions/CH37_20261015T120039Z"  # many comments
LIMIT_S = 1800


class TimeUp(Exception):
    pass


def on_alarm(*_) -> None:
    raise TimeUp


def signals(since_ms: int) -> list[dict]:
    res = sh("docker", "exec", "liveclaim-kafka", "/opt/kafka/bin/kafka-console-consumer.sh", "--bootstrap-server",
             "localhost:9092", "--topic", "lc.signal", "--from-beginning", "--timeout-ms", "15000")
    rows = [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
    return [r for r in rows if r.get("signaled_ms", 0) >= since_ms]


def stop() -> None:
    sh("docker", "exec", "liveclaim-spark-master", "pkill", "-f", "pipeline.py")
    sh(*COMPOSE, "stop")
    log("pipeline and core containers stopped")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from-min", type=float, default=20)
    ap.add_argument("--minutes", type=float, default=8)
    ap.add_argument("--speed", type=float, default=2)
    ap.add_argument("--label", default=time.strftime("%Y%m%d"))
    args = ap.parse_args()
    signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(LIMIT_S)
    result: dict = {"session": Path(SESSION).name, "from_min": args.from_min, "minutes": args.minutes}
    try:
        log("starting the core profile")
        sh(*COMPOSE, "up", "-d")
        time.sleep(60)
        sh("uv", "run", "--no-sync", "python", "-m", "liveclaim.replay.engine", "--topics-only")
        sh("docker", "exec", "liveclaim-spark-master", "pkill", "-f", "pipeline.py")
        sh("docker", "restart", "liveclaim-spark-master", "liveclaim-spark-worker")
        sh("docker", "run", "--rm", "--network", "liveclaim_default", "-e", "HADOOP_USER_NAME=root",
           "apache/hadoop:3.4.1", "hdfs", "dfs", "-fs", "hdfs://namenode:8020", "-rm", "-r", "-f", "-skipTrash",
           "/liveclaim/_checkpoints/q23_flow")
        time.sleep(15)
        subprocess.Popen(["docker", "exec", "liveclaim-spark-master", *SUBMIT], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
        time.sleep(90)
        started = int(time.time() * 1000)
        log(f"replaying {args.minutes} min of {Path(SESSION).name} at x{args.speed}")
        replay = sh("uv", "run", "--no-sync", "python", "-m", "liveclaim.replay.engine", SESSION, "--speed",
                    str(args.speed), "--from-min", str(args.from_min), "--minutes", str(args.minutes))
        result["replay"] = replay.stdout.strip().splitlines()[-2:]
        time.sleep(60)
        rows = signals(started)
        result["pipeline_running"] = bool(sh("docker", "exec", "liveclaim-spark-master", "pgrep", "-f",
                                             "pipeline.py").stdout)
        texts = [mask_mentions(r["text"]) for r in rows]
        offline = shared_classifier("models/t5").classify(texts) if texts else []
        rules = [intent_of(t) for t in texts]
        result.update({
            "signals": len(rows),
            "with_product": sum(r.get("product") is not None for r in rows),
            "by_intent": dict(collections.Counter(r["intent"] for r in rows)),
            "same_as_offline_classifier": sum(r["intent"] == o for r, o in zip(rows, offline, strict=True)),
            "same_as_rules_alone": sum(r["intent"] == u for r, u in zip(rows, rules, strict=True)),
            "classifier_differs_from_rules": sum(o != u for o, u in zip(offline, rules, strict=True)),
            "mismatches": [{"text": r["text"], "stack": r["intent"], "offline": o}
                           for r, o in zip(rows, offline, strict=True) if r["intent"] != o][:20],
            "latency_ms_median": sorted(r["signaled_ms"] - r["emitted_ms"] for r in rows)[len(rows) // 2] if rows else None,
        })
    except TimeUp:
        result["error"] = f"hard limit of {LIMIT_S} s reached"
    except Exception as e:
        result["error"] = repr(e)
    finally:
        signal.alarm(0)
        stop()
    path = OUT / f"t5_stack_{args.label}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    log(json.dumps({k: v for k, v in result.items() if k != "mismatches"}, ensure_ascii=False))
    ok = result.get("signals", 0) > 0 and result.get("same_as_offline_classifier") == result.get("signals")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
