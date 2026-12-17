"""T5 baseline on layer C (docs/models.md T5): the rule intents and the product linking against the labels.

    uv run python scripts/t5_eval.py [--split train dev test] [--classifier models/t5]

The reference is the owner's saved label when there is one, else the Haiku proposal (provisional: not reviewed yet,
and told to follow the layer B segment, so product agreement with it favours the segment). Test is scored only on
comments the owner has saved: its proposals are never a reference. Product linking compares
the pinned card at the comment with the T5 linker, the layer B segment standing in for the T3 tracker (codes outside
the streaming catalog, X01… and OUT_OF_DOMAIN, are NONE there). A mix-up between catalog entries that differ only in
size counts as right (guideline v15 §2.5, `liveclaim.dataset.catalog.size_variants`). With --classifier, the
fine-tuned intent classifier is scored next to the rules, on the same comments and with the training input (comment
text with @mentions masked, the seller's last two utterances).
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import layer_c

from liveclaim.dataset.catalog import same_product, size_variants
from liveclaim.t5 import INTENTS, IntentClassifier, ProductHistory, intent_of, product_at


def f1_table(pairs: list[tuple[str, str]]) -> tuple[float, dict]:
    out = {}
    for c in INTENTS:
        tp = sum(g == c and p == c for g, p in pairs)
        fp = sum(g != c and p == c for g, p in pairs)
        fn = sum(g == c and p != c for g, p in pairs)
        prec, rec = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
        out[c] = (prec, rec, 2 * prec * rec / (prec + rec) if prec + rec else 0.0, tp + fn)
    present = [c for c in INTENTS if out[c][3]]
    return sum(out[c][2] for c in present) / len(present), out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", nargs="+", default=["train", "dev"])
    ap.add_argument("--classifier", help="model dir of the fine-tuned classifier (models/t5)")
    args = ap.parse_args()
    model = IntentClassifier(args.classifier, threads=2) if args.classifier else None
    items, props, saved, segs = layer_c.load_items(), layer_c.proposals(), layer_c.saved(), layer_c.segments()
    cats: dict = {}
    for fold in args.split:
        rows = [r for r in items if r["split"] == fold and (r["id"] in saved or (fold != "test" and r["id"] in props))]
        if not rows:
            continue
        ref = {r["id"]: saved.get(r["id"]) or props[r["id"]] for r in rows}
        weight = {r["id"]: 1 + len(r["copies"]) for r in rows}
        pairs = [(ref[r["id"]]["intent"], intent_of(r["text"])) for r in rows]
        macro, table = f1_table(pairs)
        heavy = [p for r, p in zip(rows, pairs, strict=True) for _ in range(weight[r["id"]])]
        print(f"\n{fold}: {len(rows)} comments ({sum(r['id'] in saved for r in rows)} owner-labeled), "
              f"intent macro-F1 {macro:.3f}; counting copies {f1_table(heavy)[0]:.3f}")
        for c, (p, rc, f, n) in table.items():
            print(f"  {c:18} P {p:.2f} R {rc:.2f} F1 {f:.2f} (n={n})")
        print("  confusion (reference -> rules):", dict(Counter(f"{g}->{p}" for g, p in pairs if g != p).most_common(6)))
        if model:
            said, speech = [], {}
            for r in rows:
                if r["session_id"] not in speech:
                    speech[r["session_id"]] = layer_c.speech(r["session_id"])
                ends, texts = speech[r["session_id"]]
                k = layer_c.bisect.bisect_right(ends, r["t_ms"])
                said.append(layer_c.mask_mentions(" / ".join(texts[max(0, k - 2):k])[-300:]))
            texts = [layer_c.mask_mentions(r["text"]) for r in rows]
            for label, use_rules in (("classifier", False), ("classifier + rule NGHI (deployed)", True)):
                learned = model.classify(texts, said, rules=use_rules)
                cpairs = [(ref[r["id"]]["intent"], p) for r, p in zip(rows, learned, strict=True)]
                cmacro, ctable = f1_table(cpairs)
                cheavy = [p for r, p in zip(rows, cpairs, strict=True) for _ in range(weight[r["id"]])]
                print(f"  {label}: intent macro-F1 {cmacro:.3f}; counting copies {f1_table(cheavy)[0]:.3f}")
                for c, (p, rc, f, n) in ctable.items():
                    print(f"    {c:18} P {p:.2f} R {rc:.2f} F1 {f:.2f} (n={n})")
        hits = Counter()
        for r in rows:
            sid = r["session_id"]
            cats.setdefault(sid, layer_c.catalog(sid))
            variants = size_variants([(p["code"], p.get("name") or "") for p in cats[sid]["products"]])
            gold = ref[r["id"]]["product"]
            history = ProductHistory([[a, code if code.startswith("P") else "NONE"]
                                      for a, _, code in segs.get(r["window_id"], [])])
            hits["pinned card"] += same_product(layer_c.pinned_at(cats[sid], r["t_ms"]) or "NONE", gold, variants)
            hits["T5 (product being presented)"] += same_product(product_at(history, r["t_ms"]), gold, variants)
            hits["always NONE"] += gold == "NONE"
        print("  product accuracy: " + "; ".join(f"{k} {v / len(rows):.3f}" for k, v in hits.items()))


if __name__ == "__main__":
    main()
