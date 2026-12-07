"""Intra-annotator agreement (docs/02-du-lieu.md §5.8 step 5): the owner's blind re-label against the reviewed labels.

    uv run python scripts/agreement.py a    # layers A and B on the two re-labeled test windows
    uv run python scripts/agreement.py c    # layer C on the fixed 10% of test comments

The reviewed labels came from Claude's proposal, Claude Opus's audit and the owner's review; the re-label was made on
pages that show no proposal and no earlier label (scripts/labeling_test.py serve --relabel, scripts/layer_c.py serve
--relabel). The numbers therefore measure how far the reviewed labels sit from what the owner labels alone: one
person's consistency plus the pull of the proposal, not agreement between two annotators.

Cohen's kappa comes with a 95% bootstrap interval (2000 resamples of the compared items, seed 0). Layer A is compared
three ways: per utterance (no claim, or the highest risk level of its claims), span-F1 as T2 is scored (strict:
same words and aspect; partial: same aspect, overlap at least half of the longer span), and on spans that overlap
whatever their aspect, the aspect, risk and product of each pair. Layer B is the share of window time where both
segment lists name the same product. Products that differ only in size count as the same (guideline v15 §2.5).
While a re-label is unfinished the numbers cover what is saved and say so.
"""

import argparse
import json
import random
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import layer_c
from labeling_test import RELABEL as RELABEL_A
from labeling_test import catalog_entries
from merge_proposals import merge

from liveclaim.dataset.catalog import same_product, size_variants
from liveclaim.dataset.claims import DROPPED_SKIPS, load_eval, locate, skip_map
from liveclaim.text import normalize, word_span

RISKS = ("KHONG_RUI_RO", "CAN_CAN_CU", "VI_PHAM")
WINDOW_S = 600


def kappa(a: list, b: list) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def interval(a: list, b: list, reps: int = 2000) -> tuple[float, float]:
    rng, n, vals = random.Random(0), len(a), []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(kappa([a[i] for i in idx], [b[i] for i in idx]))
    vals.sort()
    return vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]


def report(name: str, a: list, b: list) -> None:
    if not a:
        print(f"{name}: nothing to compare")
        return
    same = sum(x == y for x, y in zip(a, b, strict=True))
    lo, hi = interval(a, b)
    print(f"{name}: {len(a)} items, same on {same} ({same / len(a):.1%}), Cohen's kappa {kappa(a, b):.3f} "
          f"(95% interval {lo:.3f}-{hi:.3f})")
    moved = Counter(f"{x}->{y}" for x, y in zip(a, b, strict=True) if x != y)
    if moved:
        print("  reviewed -> re-label: " + ", ".join(f"{k} {v}" for k, v in moved.most_common(8)))


def spans_of(window: dict, labels: dict) -> dict[int, list[tuple]]:
    """Utterance index -> (first word, end word, aspect, risk, product) of each span, for the utterances T2 keeps."""
    skips = skip_map(labels.get("skips", {}))
    out: dict[int, list[tuple]] = {}
    for i, utt in enumerate(window["utterances"]):
        if skips.get(i) in DROPPED_SKIPS or not normalize(utt["text"])[0]:
            continue
        out[i] = []
    text = {i: unicodedata.normalize("NFC", u["text"]) for i, u in enumerate(window["utterances"])}
    for span in labels["spans"]:
        i = span["u"]
        if i not in out:
            continue
        target = unicodedata.normalize("NFC", span["text"])
        start = locate(text[i], {**span, "text": target})
        rng = word_span(normalize(window["utterances"][i]["text"])[1], start, start + len(target))
        if rng is not None:
            out[i].append((rng[0], rng[1], span["aspect"], span["risk"], span.get("product") or "NONE"))
    return out


def overlap_ok(p: tuple, g: tuple) -> bool:  # as scripts/t2_eval.py
    inter = min(p[1], g[1]) - max(p[0], g[0])
    return inter > 0 and inter >= 0.5 * max(p[1] - p[0], g[1] - g[0])


def f1(tp: int, n_a: int, n_b: int) -> str:
    p, r = (tp / n_b if n_b else 0.0), (tp / n_a if n_a else 0.0)
    return f"{2 * p * r / (p + r) if p + r else 0.0:.3f} ({tp} matched; {n_a} reviewed, {n_b} re-labeled spans)"


def seconds(clock: str) -> int:
    m, s = clock.split(":")
    return int(m) * 60 + int(s)


def timeline(segments: list) -> list[str]:
    out = ["NONE"] * WINDOW_S
    for a, b, code, *_ in segments or []:
        for t in range(seconds(a), min(seconds(b), WINDOW_S)):
            out[t] = code
    return out


def layer_a() -> None:
    windows = json.loads((RELABEL_A / "windows.json").read_text(encoding="utf-8"))
    again, problems = merge(RELABEL_A, "blind re-label", prefix="hand", by="owner")
    reviewed = {w["window_id"]: lab for w, lab in load_eval("test")[0]}
    utt_a, utt_b, asp_a, asp_b, risk_a, risk_b, prod = [], [], [], [], [], [], []
    strict = partial = n_a = n_b = 0
    covered = same_time = 0
    for w in windows:
        new = again["windows"].get(str(w["window"]))
        decided = {r["u"] for r in map(json.loads, (RELABEL_A / f"hand_w{w['window']}.jsonl").open(encoding="utf-8"))
                   if isinstance(r.get("u"), int)} if (RELABEL_A / f"hand_w{w['window']}.jsonl").exists() else set()
        print(f"W{w['window']} {w['window_id']}: {len(decided)}/{len(w['utterances'])} utterances decided"
              + ("" if new and new.get("segments") else ", no segments saved"))
        if not decided:
            continue
        old = reviewed[w["window_id"]]
        variants = size_variants([(e["code"], e["name"]) for e in catalog_entries(w["catalog_text"])])
        sa, sb = spans_of(w, old), spans_of(w, new)
        for i in sorted(set(sa) & set(sb) & decided):
            ga, gb = sa[i], sb[i]
            utt_a.append(max((s[3] for s in ga), key=RISKS.index, default="NONE"))
            utt_b.append(max((s[3] for s in gb), key=RISKS.index, default="NONE"))
            n_a, n_b = n_a + len(ga), n_b + len(gb)
            strict += len({s[:3] for s in ga} & {s[:3] for s in gb})
            unused = list(ga)
            for s in gb:
                if m := next((g for g in unused if g[2] == s[2] and overlap_ok(s, g)), None):
                    unused.remove(m)
                    partial += 1
            unused = list(ga)
            for s in gb:
                if m := next((g for g in unused if overlap_ok(s, g)), None):
                    unused.remove(m)
                    asp_a.append(m[2])
                    asp_b.append(s[2])
                    risk_a.append(m[3])
                    risk_b.append(s[3])
                    prod.append(same_product(m[4], s[4], variants))
        if new and new.get("segments"):
            ta, tb = timeline(old.get("segments")), timeline(new["segments"])
            covered += WINDOW_S
            same_time += sum(same_product(x, y, variants) for x, y in zip(ta, tb, strict=True))
    if problems:
        print(f"provisional: {len(problems)} open problems in the re-label, first: {problems[0][:120]}")
    report("utterance (no claim / highest risk)", utt_a, utt_b)
    report("utterance has a claim", [x != "NONE" for x in utt_a], [x != "NONE" for x in utt_b])
    print(f"span-F1 strict {f1(strict, n_a, n_b)}")
    print(f"span-F1 partial {f1(partial, n_a, n_b)}")
    report("aspect on overlapping spans", asp_a, asp_b)
    report("risk on overlapping spans", risk_a, risk_b)
    if prod:
        print(f"product on overlapping spans: same on {sum(prod)}/{len(prod)} ({sum(prod) / len(prod):.1%})")
    if covered:
        print(f"layer B: same product over {same_time / covered:.1%} of {covered // 60} minutes")


def layer_c_agreement() -> None:
    items = layer_c.load_items()
    keep = layer_c.relabel_sample(items)
    first, second = layer_c.saved(layer_c.LABELS), layer_c.saved(layer_c.RELABEL / "labels.jsonl")
    rows = [r for r in items if r["id"] in keep and r["id"] in first and r["id"] in second]
    print(f"{len(rows)}/{len(keep)} sampled comments re-labeled")
    if not rows:
        return
    report("intent", [first[r["id"]]["intent"] for r in rows], [second[r["id"]]["intent"] for r in rows])
    cats, same = {}, []
    for r in rows:
        sid = r["session_id"]
        cats.setdefault(sid, layer_c.catalog(sid))
        variants = size_variants([(p["code"], p.get("name") or "") for p in cats[sid]["products"]])
        same.append(same_product(first[r["id"]]["product"], second[r["id"]]["product"], variants))
    print(f"product: same on {sum(same)}/{len(same)} ({sum(same) / len(same):.1%})")
    report("product named or NONE", [first[r["id"]]["product"] != "NONE" for r in rows],
           [second[r["id"]]["product"] != "NONE" for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("layer", choices=("a", "c"))
    args = ap.parse_args()
    layer_a() if args.layer == "a" else layer_c_agreement()


if __name__ == "__main__":
    main()
