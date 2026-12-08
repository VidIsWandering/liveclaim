"""Full-stack smoke test of what has not yet run on the stack: T5 inside Q23 and the VLM loop of T3.

    setsid nohup uv run python scripts/stack_smoke.py > data/benchmark/smoke.log 2>&1 &

Needs the core, ai and serve profiles up and the topics created (`replay.engine --topics-only`). Starts llm and vlm
(LLM_THREADS=3), resets like the benchmark (checkpoints, serving tables, assessor offsets), runs `q0 q1 q23`, and
replays two staged sessions at their original pace. Then it records what reached each topic and table: claims,
signals by intent, alerts by kind, assessments of AUDIENCE alerts (there should be none), VLM requests and answers by
status, the claims and alerts that carry a VLM answer, and one AI reason asked for as a moderator would
(DRAFT_MODE=on_demand). The result goes to data/benchmark/smoke_<label>.json.
At the end the pipeline, llm and vlm are stopped and the core stack is left up for whatever runs next.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import requests
from confluent_kafka import Producer

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import BOOTSTRAP, open_alert
from benchmark_protocol import COMPOSE, OUT, SUBMIT, log, psql, reset, sh

ARCHIVE = Path("/mnt/d/liveclaim/sessions")
SESSIONS = ["CH02_20261015T130920Z", "CH04_20261010T125451Z"]  # staged on HDFS for the benchmark


def topic(name: str, since_ms: int) -> list[dict]:
    """Messages of a topic asked after `since_ms` (the VLM topics carry asked_ms)."""
    res = sh("docker", "exec", "liveclaim-kafka", "/opt/kafka/bin/kafka-console-consumer.sh", "--bootstrap-server",
             "localhost:9092", "--topic", name, "--from-beginning", "--timeout-ms", "15000")
    rows = [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
    return [r for r in rows if r.get("asked_ms", 0) >= since_ms]


def counts(query: str) -> dict:
    """{value: count} from a `SELECT COUNT(*), column ... GROUP BY column`."""
    return {value: int(n) for n, value in (line.split("|", 1) for line in psql(query).splitlines() if "|" in line)}


def ask_draft() -> dict:
    """One AI reason asked for as a moderator would, and how it came back."""
    asked = time.time()
    alert = open_alert(Producer({"bootstrap.servers": BOOTSTRAP}))
    if not alert:
        return {"draft_alert": None}
    source = "pending"
    while source == "pending" and time.time() - asked < 300:
        time.sleep(5)
        source = psql(f"SELECT source FROM assessments WHERE alert_id = '{alert}'").strip()
    reason = psql(f"SELECT reason FROM assessments WHERE alert_id = '{alert}'").strip()
    return {"draft_alert": alert, "draft_source": source, "draft_reason": reason,
            "draft_seconds": round(time.time() - asked)}


def check(started: int, draft: dict, vlm: bool = True) -> dict:
    asks = topic("lc.vision_request", started)
    answers = topic("lc.vision", started)
    seconds = [a["seconds"] for a in answers if a["status"] == "answered" and a["seconds"]]
    try:
        dashboard = requests.get("http://localhost:28501/", timeout=10).status_code
    except requests.RequestException as e:
        dashboard = repr(e)
    return {
        "claims": int(psql("SELECT COUNT(*) FROM claims") or 0),
        "claims_unsure": int(psql("SELECT COUNT(*) FROM claims WHERE product_score < 0.6") or 0),
        "signals_by_intent": counts("SELECT COUNT(*), intent FROM signals GROUP BY intent"),
        "signals_with_product": int(psql("SELECT COUNT(*) FROM signals WHERE product IS NOT NULL") or 0),
        "alerts_by_kind": counts("SELECT COUNT(*), kind FROM alerts GROUP BY kind"),
        "assessed_audience_alerts": int(psql("SELECT COUNT(*) FROM assessments s JOIN alerts a USING (alert_id) "
                                             "WHERE a.kind = 'AUDIENCE'") or 0),
        "assessments_by_source": counts("SELECT COUNT(*), source FROM assessments GROUP BY source"),
        "vision_requests": len(asks),
        "vision_answers_by_status": {s: sum(a["status"] == s for a in answers)
                                     for s in sorted({a["status"] for a in answers})},
        "vision_answer_seconds_median": statistics.median(seconds) if seconds else None,
        "vision_changed_product": sum(a["status"] == "answered" and a["product"] != a["tracker"] for a in answers),
        "claims_with_vision": int(psql("SELECT COUNT(*) FROM claims WHERE vision IS NOT NULL") or 0),
        "alerts_with_vision": int(psql("SELECT COUNT(*) FROM alerts WHERE vision IS NOT NULL") or 0),
        "pipeline_running": bool(sh("docker", "exec", "liveclaim-spark-master", "pgrep", "-f", "pipeline.py").stdout),
        "dashboard_http": dashboard,
        **draft,
        "vlm_log_tail": sh("docker", "logs", "--tail", "15", "liveclaim-vlm").stdout.splitlines() if vlm else [],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--minutes", type=float, default=12)
    ap.add_argument("--from-min", type=float, default=10)
    ap.add_argument("--label", default=time.strftime("%Y%m%d"))
    ap.add_argument("--no-vlm", action="store_true", help="the LLM only, as in the demo")
    ap.add_argument("--sessions", nargs="+", default=SESSIONS, help="staged sessions to replay")
    args = ap.parse_args()
    models = ["llm"] if args.no_vlm else ["llm", "vlm"]
    subprocess.run([*COMPOSE, "--profile", "llm", "up", "-d", *models], check=False, capture_output=True,
                   env={**os.environ, "LLM_THREADS": "3", "LLM_THREADS_BATCH": "3"})
    time.sleep(60)
    reset()
    psql("TRUNCATE signals")
    time.sleep(10)
    subprocess.Popen(["docker", "exec", "liveclaim-spark-master", *SUBMIT], stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    time.sleep(90)
    started = int(time.time() * 1000)
    log(f"replaying {len(args.sessions)} sessions for {args.minutes} min")
    sh("uv", "run", "--no-sync", "python", "-m", "liveclaim.replay.engine", *[str(ARCHIVE / s) for s in args.sessions],
       "--speed", "1", "--stagger", "1", "--from-min", str(args.from_min), "--minutes", str(args.minutes))
    log("replay done; waiting for the last VLM answers")
    time.sleep(180)
    result = check(started, ask_draft(), not args.no_vlm)
    path = OUT / f"smoke_{args.label}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    log(json.dumps({k: v for k, v in result.items() if k != "vlm_log_tail"}, ensure_ascii=False))
    sh("docker", "exec", "liveclaim-spark-master", "pkill", "-f", "pipeline.py")
    sh(*COMPOSE, "--profile", "llm", "stop", *models)
    log(f"written {path}; pipeline and {', '.join(models)} stopped")
    sys.exit(0 if result["claims"] > 0 and result["pipeline_running"] else 1)


if __name__ == "__main__":
    main()
