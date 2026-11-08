"""Summary tables of the benchmark protocol (scripts/benchmark_protocol.py) for docs/05-danh-gia.md §2.

    uv run python scripts/benchmark_summary.py [--labels protocol_r1 protocol_r2] [--llm protocol_llm_r1]

Latency per N and repetition, the CPU share of the busiest containers over the measured part (docker stats, 100 =
one core), and from the micro-batch progress log the trigger time of each query, which is where the latency floor
comes from. With the LLM run, also how long the legal basis and the drafted reason took after the alert.
"""

import argparse
import json
import statistics
from pathlib import Path

OUT = Path("data/benchmark")
CONTAINERS = ("spark-worker", "spark-master", "asr", "kafka", "namenode", "assessor", "llm")


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def mem_gib(text: str) -> float:
    value = float(text.rstrip("GiBMK"))
    return value if text.endswith("GiB") else value / 1024 if text.endswith("MiB") else value / 1024 ** 2


def run_row(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    lat = d["latency"]
    measured = [s for s in d["samples"] if s["t"] >= d["warmup"] * 60]
    cpu = {c: statistics.mean(s["stats"][c]["cpu"] for s in measured if c in s["stats"])
           for c in CONTAINERS if any(c in s["stats"] for s in measured)}
    worker_mem = max(mem_gib(s["stats"]["spark-worker"]["mem"]) for s in measured if "spark-worker" in s["stats"])
    minutes = d["minutes"] - d["warmup"]
    return {"n": d["streams"], "transcript": lat["transcript"]["p95"], "claim50": lat["claim"]["p50"],
            "claim": lat["claim"]["p95"], "verdict": lat["verdict"]["p95"],
            "alert": lat.get("alert", {}).get("p95"), "alerts": lat.get("alert", {}).get("n", 0),
            "claims_min": lat["claim"]["n"] / minutes, "backlog": d["backlog_max"], "cpu": cpu, "mem": worker_mem}


def progress(path: Path) -> dict[str, dict]:
    by: dict[str, list[dict]] = {}
    for line in path.open(encoding="utf-8"):
        p = json.loads(line)
        by.setdefault(p["name"], []).append(p)
    out = {}
    for name, rows in sorted(by.items()):
        busy = [r for r in rows if r["numInputRows"] > 0]
        out[name] = {"batches": len(rows), "busy": len(busy),
                     "trigger_p50": pct([r["durationMs"]["triggerExecution"] for r in busy], 0.5),
                     "trigger_p95": pct([r["durationMs"]["triggerExecution"] for r in busy], 0.95),
                     "rows": statistics.mean(r["numInputRows"] for r in busy) if busy else 0}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", nargs="+", default=["protocol_r1", "protocol_r2"])
    ap.add_argument("--llm", nargs="*", default=["protocol_llm_r1"])
    args = ap.parse_args()
    runs = {(lab, n): run_row(OUT / f"{lab}_{n}.json") for lab in args.labels + args.llm
            for n in (1, 2, 4, 8, 16) if (OUT / f"{lab}_{n}.json").exists()}
    print("| Run | N | Transcript p95 | Claim p50 | Claim p95 | Verdict p95 | Alert p95 (n) | Claims/min | Backlog max |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (lab, n), r in sorted(runs.items(), key=lambda kv: (kv[0][0] in args.llm, kv[0][1], kv[0][0])):
        alert = f"{r['alert']:.1f} ({r['alerts']})" if r["alert"] is not None else "-"
        print(f"| {lab} | {n} | {r['transcript']:.2f} | {r['claim50']:.2f} | {r['claim']:.2f} | {r['verdict']:.2f} | "
              f"{alert} | {r['claims_min']:.1f} | {r['backlog']} |")
    print("\nCPU over the measured part (100 = one core) and Spark worker memory:\n")
    print("| Run | N | " + " | ".join(CONTAINERS) + " | Worker GiB |")
    print("|---|---|" + "---|" * (len(CONTAINERS) + 1))
    for (lab, n), r in sorted(runs.items(), key=lambda kv: (kv[0][0] in args.llm, kv[0][1], kv[0][0])):
        cells = " | ".join(f"{r['cpu'][c]:.0f}" if c in r["cpu"] else "-" for c in CONTAINERS)
        print(f"| {lab} | {n} | {cells} | {r['mem']:.2f} |")
    print("\nMicro-batches with input (trigger time ms, p50 / p95; mean input rows):\n")
    for (lab, n) in sorted(runs, key=lambda k: (k[0] in args.llm, k[1], k[0])):
        path = OUT / f"progress_{lab}_{n}.jsonl"
        if path.exists():
            cells = "; ".join(f"{q} {v['trigger_p50']:.0f}/{v['trigger_p95']:.0f} ({v['busy']} of {v['batches']}, "
                              f"{v['rows']:.1f} rows)" for q, v in progress(path).items())
            print(f"- {lab} N={n}: {cells}")
    for lab in args.llm:
        for n in (1, 2, 4, 8, 16):
            path = OUT / f"{lab}_{n}_assessments.json"
            if not path.exists():
                continue
            rows = json.loads(path.read_text(encoding="utf-8"))
            basis = [r["legal_basis_ms"] / 1000 for r in rows if r["legal_basis_ms"] is not None]
            llm = [r["draft_ms"] / 1000 for r in rows if r["source"] == "llm" and r["draft_ms"] is not None]
            sources = {s: sum(r["source"] == s for r in rows) for s in {r["source"] for r in rows}}
            print(f"\n{lab} N={n} assessments: {len(rows)} ({sources}); legal basis p50 {pct(basis, .5):.1f} s, "
                  f"p95 {pct(basis, .95):.1f} s; LLM draft p50 {pct(llm, .5):.0f} s, p95 {pct(llm, .95):.0f} s, "
                  f"max {max(llm, default=float('nan')):.0f} s")


if __name__ == "__main__":
    main()
