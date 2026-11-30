"""T2 on labeled windows with the deployed ONNX int8 model, on this machine (docs/05-danh-gia.md).

    uv run python scripts/t2_eval.py --set dev     # dev batches d01-d06; provisional while any is unreviewed
    uv run python scripts/t2_eval.py --set val     # the held-out train channels the Kaggle kernel picks epochs on
    uv run python scripts/t2_eval.py --set test    # test batches t01-t06, only those the owner has reviewed

The metrics are score() of kaggle/t2/train.py, copied here because that file imports torch: strict and partial
span-F1 (partial: same aspect, overlap at least half of the longer span), word level, per aspect, risk macro-F1 on
gold spans and end to end on partial matches. One utterance per model call, as in the pipeline (int8 activations
are scaled per batch). Results by channel group too, into data/derived/t2_eval_<set>.json, and the predictions
into t2_eval_<set>_predictions.jsonl beside it (scripts/t4_eval.py --dev and --test read them).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from liveclaim.dataset.claims import SPLIT, load_eval, load_windows, val_channels, window_examples
from liveclaim.t2 import ClaimExtractor

ASPECTS = ["CONG_DUNG", "THANH_PHAN_AN_TOAN", "XUAT_XU_CHUNG_NHAN", "GIA", "KHUYEN_MAI", "BAO_HANH_DOI_TRA"]
RISKS = ["KHONG_RUI_RO", "CAN_CAN_CU", "VI_PHAM"]
MODEL = Path("models/t2")


def overlap_ok(p, g) -> bool:
    inter = min(p[1], g[1]) - max(p[0], g[0])
    return inter > 0 and inter >= 0.5 * max(p[1] - p[0], g[1] - g[0])


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return {"p": round(p, 4), "r": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "n_gold": n_gold}


def macro_f1(gold: list[int], pred: list[int]) -> dict:
    out = {}
    for i, name in enumerate(RISKS):
        tp = sum(g == i and p == i for g, p in zip(gold, pred, strict=True))
        out[name] = prf(tp, sum(p == i for p in pred), sum(g == i for g in gold))
    return {"macro_f1": round(float(np.mean([v["f1"] for v in out.values()])), 4), **out}


def word_level(preds: list[dict]) -> dict:
    tp = n_pred = n_gold = 0
    for d in preds:
        gold = {i: s[2] for s in d["gold"] for i in range(s[0], s[1])}
        pred = {i: s[2] for s in d["pred"] for i in range(s[0], s[1])}
        n_pred += len(pred)
        n_gold += len(gold)
        tp += sum(gold.get(i) == aspect for i, aspect in pred.items())
    return prf(tp, n_pred, n_gold)


def score(preds: list[dict]) -> dict:
    """preds: {"gold": [(a, b, aspect, risk)], "pred": [(a, b, aspect, risk)], "gold_risk_pred": [risk]}."""
    tp_strict = tp_partial = n_pred = n_gold = 0
    per: dict[str, list[int]] = {a: [0, 0, 0, 0] for a in ASPECTS}  # strict tp, partial tp, pred, gold
    risk_gold, risk_pred, e2e_gold, e2e_pred = [], [], [], []
    has_gold = has_pred = has_both = 0
    for d in preds:
        gold, pred = d["gold"], d["pred"]
        n_pred += len(pred)
        n_gold += len(gold)
        has_gold += bool(gold)
        has_pred += bool(pred)
        has_both += bool(gold) and bool(pred)
        for s in pred:
            per[s[2]][2] += 1
        for s in gold:
            per[s[2]][3] += 1
        exact = {tuple(g[:3]) for g in gold} & {tuple(p[:3]) for p in pred}
        tp_strict += len(exact)
        for e in exact:
            per[e[2]][0] += 1
        unused = list(gold)
        for p in pred:
            match = next((g for g in unused if g[2] == p[2] and overlap_ok(p, g)), None)
            if match:
                unused.remove(match)
                tp_partial += 1
                per[p[2]][1] += 1
                e2e_gold.append(RISKS.index(match[3]))
                e2e_pred.append(RISKS.index(p[3]))
        risk_gold += [RISKS.index(g[3]) for g in gold]
        risk_pred += [RISKS.index(r) for r in d["gold_risk_pred"]]
    return {"strict": prf(tp_strict, n_pred, n_gold), "partial": prf(tp_partial, n_pred, n_gold),
            "word_level": word_level(preds), "utterance_has_claim": prf(has_both, has_pred, has_gold),
            "per_aspect": {a: {"strict": prf(v[0], v[2], v[3])["f1"], "partial": prf(v[1], v[2], v[3])["f1"],
                               "n_gold": v[3]} for a, v in per.items()},
            "risk_on_gold_spans": macro_f1(risk_gold, risk_pred),
            "risk_end_to_end": macro_f1(e2e_gold, e2e_pred)}


def predict(model: ClaimExtractor, examples: list[dict]) -> list[dict]:
    out = []
    for ex in examples:
        text = " ".join(ex["words"])  # already normalized: words_of gives the same words back
        context = [" ".join(c) for c in ex["context"]]
        raw = model.outputs([(text, context)])[0]
        claims = model._claims(*raw) if raw else []
        gold = [tuple(s) for s in ex["spans"]]
        out.append({"id": ex["id"], "group": ex["group"], "words": ex["words"], "gold": gold,
                    "pred": [(c.start, c.end, c.aspect, c.risk) for c in claims],
                    "gold_risk_pred": [model.span_risk(raw[1], raw[3], a, b)[0] if raw else RISKS[0]
                                       for a, b, _, _ in gold]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", choices=["dev", "val", "test"], default="dev")
    args = ap.parse_args()
    if args.set in ("dev", "test"):
        pairs, unreviewed = load_eval(args.set)
    else:
        pairs = load_windows()
        split = json.loads(SPLIT.read_text(encoding="utf-8"))
        held_out = val_channels(split, {w["session_id"].split("_")[0] for w, _ in pairs})
        pairs = [(w, labels) for w, labels in pairs if w["session_id"].split("_")[0] in held_out]
        unreviewed = []
    if not pairs:
        raise SystemExit(f"{args.set}: no batch to score yet ({', '.join(unreviewed)} not reviewed)")
    examples = [e for w, labels in pairs for e in window_examples(w, labels)[0]]
    model = ClaimExtractor(MODEL)
    preds = predict(model, examples)
    result = {"set": args.set, "windows": len(pairs), "utterances": len(examples),
              "provisional": bool(unreviewed) and args.set == "dev", "unreviewed_batches": unreviewed, "all": score(preds),
              "by_group": {g: score([p for p in preds if p["group"] == g]) for g in sorted({p["group"] for p in preds})}}
    out = Path(f"data/derived/t2_eval_{args.set}.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    with out.with_name(f"t2_eval_{args.set}_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in preds:  # the format of the Kaggle run's val_predictions.jsonl, which t4_eval reads
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    a = result["all"]
    note = "left out until reviewed" if args.set == "test" else "not reviewed"
    print(f"{args.set}: {len(pairs)} windows, {len(examples)} utterances, {a['strict']['n_gold']} gold spans"
          + (f" (PARTIAL: {', '.join(unreviewed)} {note})" if unreviewed else ""))
    for name in ("strict", "partial", "word_level", "utterance_has_claim"):
        m = a[name]
        print(f"  {name:20} P {m['p']:.3f}  R {m['r']:.3f}  F1 {m['f1']:.3f}")
    print("  per aspect (partial F1, n):", ", ".join(f"{k} {v['partial']:.2f} ({v['n_gold']})"
                                                     for k, v in a["per_aspect"].items()))
    for name in ("risk_on_gold_spans", "risk_end_to_end"):
        m = a[name]
        print(f"  {name:20} macro-F1 {m['macro_f1']:.3f}  "
              + "  ".join(f"{r} {m[r]['f1']:.2f} ({m[r]['n_gold']})" for r in RISKS))
    for g, m in result["by_group"].items():
        print(f"  group {g:9} partial F1 {m['partial']['f1']:.3f} (n {m['partial']['n_gold']})  "
              f"risk macro-F1 on gold {m['risk_on_gold_spans']['macro_f1']:.3f}")
    print("written", out)


if __name__ == "__main__":
    main()
