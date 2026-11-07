"""Evaluate T4 on the held-out channels (docs/05-danh-gia.md): risk level and citations, three ways.

    uv run python scripts/t4_eval.py --no-llm                     # precedent vote against T2, all claims
    uv run python scripts/t4_eval.py --url http://localhost:28090 --per-class 20

Precedents are the reviewed claims of the train channels. Claims come from the seven held-out channels, on gold
spans, so the level is judged apart from span extraction. A citation counts when the claim has reviewed rules and
at least one cited article belongs to them.
"""

import argparse
import collections
import json
import random
import time
import urllib.request
from pathlib import Path

import numpy as np

from liveclaim.dataset.claims import SPLIT, load_windows, val_channels
from liveclaim.embed import Embedder
from liveclaim.legal import RULE_CHUNKS, load_chunks
from liveclaim.t4 import (
    RISKS,
    Precedent,
    parse_reply,
    request_body,
    system_prompt,
    user_prompt,
    vote,
)
from liveclaim.text import words_of

NEIGHBOURS = 7


def load_claims() -> tuple[list[dict], list[dict]]:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    pairs = load_windows()
    held_out = val_channels(split, {w["session_id"].split("_")[0] for w, _ in pairs})
    held, past = [], []
    for window, labels in pairs:
        target = held if window["session_id"].split("_")[0] in held_out else past
        target += [{"text": s["text"], "aspect": s["aspect"], "risk": s["risk"], "rules": tuple(s.get("rules", [])),
                    "product": s.get("product")} for s in labels["spans"]]
    unique = {c["text"]: c for c in past}
    return held, sorted(unique.values(), key=lambda c: c["text"])


def report(name: str, pairs: list[tuple[str, str]]) -> None:
    f1s = []
    detail = []
    for r in RISKS:
        tp = sum(g == r and p == r for g, p in pairs)
        predicted = sum(p == r for _, p in pairs)
        actual = sum(g == r for g, _ in pairs)
        precision = tp / predicted if predicted else 0
        recall = tp / actual if actual else 0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0)
        detail.append(f"{r[:6]} P {precision:.2f} R {recall:.2f}")
    print(f"{name:34} macro-F1 {sum(f1s) / 3:.3f}  " + "  ".join(detail) + f"  n={len(pairs)}", flush=True)


def t2_on_gold() -> dict[str, str]:
    """T2's level on gold spans of the held-out channels, from the run's saved predictions."""
    out = {}
    for line in Path("data/t2/t2/val_predictions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for gold, risk in zip(row["gold"], row["gold_risk_pred"], strict=True):
            out[" ".join(row["words"][gold[0]:gold[1]])] = risk
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--url", default="http://localhost:28090")
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("data/t4/eval.jsonl"))
    args = ap.parse_args()
    held, past = load_claims()
    embedder = Embedder("models/embed/multilingual-e5-small", threads=4)
    index = np.stack([embedder.passage(c["text"]) for c in past])

    def neighbours(text: str) -> list[Precedent]:
        scores = index @ embedder.query(text)
        return [Precedent(past[i]["text"], past[i]["risk"], past[i]["rules"], float(scores[i]))
                for i in np.argsort(-scores)[:NEIGHBOURS]]

    print(len(held), "held-out claims,", len(past), "precedents")
    t2 = t2_on_gold()
    known = [c for c in held if " ".join(words_of(c["text"])) in t2]
    report("T2", [(c["risk"], t2[" ".join(words_of(c["text"]))]) for c in known])
    report("Precedent vote (7, e5-small)", [(c["risk"], vote(neighbours(c["text"]))[0]) for c in held])
    if args.no_llm:
        return
    rng = random.Random(363)
    by_risk = collections.defaultdict(list)
    for c in held:
        by_risk[c["risk"]].append(c)
    sample = [c for r in RISKS for c in rng.sample(by_risk[r], min(args.per_class, len(by_risk[r])))]
    system = system_prompt({c.id: c for c in load_chunks()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows, seconds = [], []
    with args.out.open("w", encoding="utf-8") as f:
        for i, c in enumerate(sample):
            near = neighbours(c["text"])
            body = request_body(system, user_prompt(c["text"], c["aspect"], c["product"], near[:5]))
            started = time.time()
            req = urllib.request.Request(f"{args.url}/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as res:
                reply = json.load(res)
            seconds.append(time.time() - started)
            try:
                out = parse_reply(reply["choices"][0]["message"]["content"])
            except (ValueError, KeyError) as e:
                print("bad reply", repr(e)[:80], flush=True)
                continue
            rows.append((c, out))
            f.write(json.dumps({"claim": c, "reply": out, "seconds": round(seconds[-1], 1)}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 9:
                print(f"{i + 1}/{len(sample)} median {sorted(seconds)[len(seconds) // 2]:.1f} s", flush=True)
    report("LLM + precedents", [(c["risk"], o["risk"]) for c, o in rows])
    report("Same sample: precedent vote", [(c["risk"], vote(neighbours(c["text"]))[0]) for c, _ in rows])
    same = [(c["risk"], t2[" ".join(words_of(c["text"]))]) for c, _ in rows if " ".join(words_of(c["text"])) in t2]
    report("Same sample: T2", same)
    ruled = [(c, o) for c, o in rows if c["rules"]]
    good = sum(any(a == g or a.startswith(g + ":") for a in o["articles"] for r in c["rules"] for g in RULE_CHUNKS.get(r, []))
               for c, o in ruled)
    print(f"citation fits a reviewed rule: {good}/{len(ruled)}; seconds per call: median "
          f"{sorted(seconds)[len(seconds) // 2]:.1f}, first {seconds[0]:.1f}, max {max(seconds):.1f}")


if __name__ == "__main__":
    main()
