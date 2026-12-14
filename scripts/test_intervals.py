"""95% bootstrap intervals for the test numbers of docs/05-danh-gia.md §1c (T2–T5), from the same code paths as the
evaluation scripts, so the point values match the table.

    uv run python scripts/test_intervals.py [--resamples 2000] [--out data/derived/test_intervals.json]

Resampling unit: the item each metric counts (utterance for T2, claim for T3 and T4, comment for T5), percentile
intervals, seed 363. T3 also gets an interval by window (12 test windows), because its errors cluster by channel
(misleading pinned cards). Paired differences use the same resamples for both systems.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np


def interval(values: list[float]) -> list[float]:
    return [round(float(np.percentile(values, 2.5)), 3), round(float(np.percentile(values, 97.5)), 3)]


def boot(n: int, stat, resamples: int, rng: random.Random, clusters: list | None = None) -> list:
    """stat(indices) on `resamples` resamples of range(n), or of whole clusters when clusters (one key per item)."""
    out = []
    if clusters is None:
        for _ in range(resamples):
            out.append(stat([rng.randrange(n) for _ in range(n)]))
        return out
    groups: dict = {}
    for i, c in enumerate(clusters):
        groups.setdefault(c, []).append(i)
    keys = list(groups)
    for _ in range(resamples):
        out.append(stat([i for _ in keys for i in groups[rng.choice(keys)]]))
    return out


def macro(pairs: list[tuple[str, str]], labels: list[str], present_only: bool = False) -> float:
    f1s = []
    for c in labels:
        tp = sum(g == c and p == c for g, p in pairs)
        pred = sum(p == c for _, p in pairs)
        gold = sum(g == c for g, _ in pairs)
        if present_only and not gold:
            continue
        prec, rec = tp / pred if pred else 0.0, tp / gold if gold else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def t2(resamples: int, rng: random.Random) -> dict:
    from t2_eval import score
    lines = Path("data/derived/t2_eval_test_predictions.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line]
    point = score(rows)
    keys = {"partial": lambda m: m["partial"]["f1"], "strict": lambda m: m["strict"]["f1"],
            "word_level": lambda m: m["word_level"]["f1"], "risk_on_gold_spans": lambda m: m["risk_on_gold_spans"]["macro_f1"]}
    samples = boot(len(rows), lambda idx: score([rows[i] for i in idx]), resamples, rng)
    return {k: {"value": f(point), "ci": interval([f(s) for s in samples])} for k, f in keys.items()} | {"n": len(rows)}


def t3(resamples: int, rng: random.Random) -> dict:
    import t3_eval
    from t3_eval import GRID, NONE, Params, load, predict

    from liveclaim.dataset.catalog import same_product
    windows = load(False, True)
    train = [w for w in windows if w["fold"] == "train"]
    test = [w for w in windows if w["fold"] == "test"]
    best, params = -1.0, None
    for combo in itertools.product(*GRID.values()):
        p = Params(*combo)
        value = t3_eval.score(train, lambda w, p=p: predict(w, p))["claim_catalog"]
        if value > best:
            best, params = value, p
    systems = {"online": lambda w: predict(w, params),
               "pinned_only": lambda w: [p if p in w["codes"] else NONE for p in w["pins"]]}
    items = []  # (window index, {system: hit})
    for k, w in enumerate(test):
        preds = {name: f(w) for name, f in systems.items()}
        for u, product in w["claims"]:
            items.append((k, {name: same_product(pr[u], product, w["variants"]) for name, pr in preds.items()}))
    out: dict = {"n_claims": len(items), "n_windows": len(test), "params": str(params)}

    def acc(idx: list[int], name: str) -> float:
        return sum(items[i][1][name] for i in idx) / len(idx)

    for unit, clusters in (("claim", None), ("window", [k for k, _ in items])):
        samples = boot(len(items), lambda idx: {n: acc(idx, n) for n in systems}, resamples, rng, clusters)
        for name in systems:
            out.setdefault(name, {"value": round(acc(list(range(len(items))), name), 3)})[f"ci_by_{unit}"] = \
                interval([s[name] for s in samples])
        out[f"online_minus_pinned_ci_by_{unit}"] = interval([s["online"] - s["pinned_only"] for s in samples])
    return out


def t4(resamples: int, rng: random.Random) -> dict:
    from t4_eval import NEIGHBOURS, load_claims, t2_on_gold

    from liveclaim.embed import Embedder
    from liveclaim.t4 import RISKS, Precedent, combine, vote
    from liveclaim.text import words_of
    held, past = load_claims("test")
    embedder = Embedder("models/embed/multilingual-e5-small", threads=4)
    index = np.stack([embedder.passage(c["text"]) for c in past])

    def neighbours(text: str) -> list[Precedent]:
        scores = index @ embedder.query(text)
        return [Precedent(past[i]["text"], past[i]["risk"], past[i]["rules"], float(scores[i]), "label", past[i]["why"])
                for i in np.argsort(-scores)[:NEIGHBOURS]]

    level = t2_on_gold(Path("data/derived/t2_eval_test_predictions.jsonl"))
    known = [c for c in held if " ".join(words_of(c["text"])) in level]
    rows = [(c["risk"], level[" ".join(words_of(c["text"]))], vote(neighbours(c["text"]))[0]) for c in known]
    systems = {"t2": lambda r: r[1], "vote": lambda r: r[2], "deployed": lambda r: combine(r[1], r[2])}

    def stat(idx: list[int]) -> dict:
        out = {name: macro([(rows[i][0], f(rows[i]) or "") for i in idx], RISKS) for name, f in systems.items()}
        dep = [(rows[i][0], combine(rows[i][1], rows[i][2])) for i in idx]
        tp = sum(g == p == "VI_PHAM" for g, p in dep)
        pred, gold = sum(p == "VI_PHAM" for _, p in dep), sum(g == "VI_PHAM" for g, _ in dep)
        return out | {"vi_pham_p": tp / pred if pred else 0.0, "vi_pham_r": tp / gold if gold else 0.0}

    point = stat(list(range(len(rows))))
    samples = boot(len(rows), stat, resamples, rng)
    out = {k: {"value": round(v, 3), "ci": interval([s[k] for s in samples])} for k, v in point.items()}
    out["deployed_minus_t2"] = {"value": round(point["deployed"] - point["t2"], 3),
                                "ci": interval([s["deployed"] - s["t2"] for s in samples])}
    return out | {"n": len(rows)}


def t5(resamples: int, rng: random.Random) -> dict:
    import layer_c

    from liveclaim.t5 import INTENTS, IntentClassifier, intent_of
    items, saved = layer_c.load_items(), layer_c.saved()
    rows = [r for r in items if r["split"] == "test" and r["id"] in saved]
    gold = [saved[r["id"]]["intent"] for r in rows]
    said, speech = [], {}
    for r in rows:
        if r["session_id"] not in speech:
            speech[r["session_id"]] = layer_c.speech(r["session_id"])
        ends, texts = speech[r["session_id"]]
        k = layer_c.bisect.bisect_right(ends, r["t_ms"])
        said.append(layer_c.mask_mentions(" / ".join(texts[max(0, k - 2):k])[-300:]))
    model = IntentClassifier("models/t5", threads=2)
    texts = [layer_c.mask_mentions(r["text"]) for r in rows]
    preds = {"rules": [intent_of(r["text"]) for r in rows],
             "classifier": model.classify(texts, said, rules=False),
             "deployed": model.classify(texts, said, rules=True)}

    def stat(idx: list[int]) -> dict:
        return {name: macro([(gold[i], p[i]) for i in idx], INTENTS, present_only=True) for name, p in preds.items()}

    point = stat(list(range(len(rows))))
    samples = boot(len(rows), stat, resamples, rng)
    out = {k: {"value": round(v, 3), "ci": interval([s[k] for s in samples])} for k, v in point.items()}
    out["deployed_minus_rules"] = {"value": round(point["deployed"] - point["rules"], 3),
                                   "ci": interval([s["deployed"] - s["rules"] for s in samples])}
    return out | {"n": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--only", nargs="+", choices=["t2", "t3", "t4", "t5"], default=["t2", "t3", "t4", "t5"])
    ap.add_argument("--out", type=Path, default=Path("data/derived/test_intervals.json"))
    args = ap.parse_args()
    result = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    for name in args.only:
        result[name] = globals()[name](args.resamples, random.Random(363))
        print(name, json.dumps(result[name], ensure_ascii=False), flush=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
