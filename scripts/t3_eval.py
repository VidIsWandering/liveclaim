"""Evaluate T3 baselines on the reviewed layer B windows (docs/05-danh-gia.md): the product of each
utterance against the gold segment, and of each claim against its gold product.

    uv run python scripts/t3_eval.py [--dev] [--test]

Parameters are picked on the train fold and reported on the val fold of `liveclaim.dataset.claims`:
seven train channels that T2 also holds out until dev labels exist. `--dev` also reports the dev batches, with their
audited labels even before the owner's review (provisional numbers). `--test` reports the test batches the owner has
reviewed (`liveclaim.dataset.claims.load_eval`).

A mix-up between catalog entries of one line that differ only in size counts as right (guideline v15 §2.5,
`liveclaim.dataset.catalog.size_variants`); the strict row shows the online tracker without that allowance.
"""

import argparse
import itertools
import json
import re

import numpy as np

from liveclaim.dataset.catalog import same_product, size_variants
from liveclaim.dataset.claims import SPLIT, load_eval, load_windows, val_channels
from liveclaim.t3 import (
    NONE,
    Params,
    catalog_terms,
    emissions,
    fixed_lag,
    lexical_scores,
    transition,
)
from liveclaim.text import words_of

SKIP_GOLD = {"OUT_OF_DOMAIN"}
GRID = {"stay": (0.8, 0.9, 0.95, 0.98), "pin": (0.0, 1.0, 2.0, 3.0, 4.0), "lex": (0.0, 0.25, 0.5, 1.0, 2.0),
        "none": (-1.0, 0.0, 1.0, 2.0)}


def seconds(mmss: str) -> float:
    minutes, secs = mmss.split(":")
    return int(minutes) * 60 + int(secs)


def at(intervals: list, t: float) -> str | None:
    """The code of the interval covering time t."""
    for row in intervals:
        if seconds(row[0]) <= t < seconds(row[1]):
            return row[2]
    return None


def load(dev: bool = False, test: bool = False) -> list[dict]:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    pairs = load_windows()
    held_out = val_channels(split, {w["session_id"].split("_")[0] for w, _ in pairs})
    for fold, wanted in (("dev", dev), ("test", test)):
        if wanted:
            more, unreviewed = load_eval(fold)
            pairs += more
            if unreviewed:
                print(f"{fold}: {', '.join(unreviewed)} not reviewed" + (", left out" if fold == "test" else ""))
    dev_channels = {c["code"] for c in split["channels"] if c["split"] == "dev"}
    test_channels = {c["code"] for c in split["channels"] if c["split"] == "test"}
    windows = []
    for window, labels in pairs:
        channel = window["session_id"].split("_")[0]
        if not labels.get("segments") or "pins" not in window:  # the pilot window predates pin extraction
            continue
        rows = re.findall(r"^(P\d+) \[[^\]]*\] (.*)$", window["catalog_text"], re.MULTILINE)
        codes, names = [c for c, _ in rows], [n for _, n in rows]
        if not codes:
            continue
        terms = catalog_terms(names)
        utts = window["utterances"]
        scores = np.array([lexical_scores(words_of(u["text"]), terms) for u in utts])
        pins = [at(window["pins"], u["end"]) for u in utts]
        gold = [at(labels["segments"], (u["start"] + u["end"]) / 2) or NONE for u in utts]
        claims = [(s["u"], s["product"]) for s in labels["spans"] if re.fullmatch(r"[PX]\d+", s["product"])]
        fold = ("dev" if channel in dev_channels else "test" if channel in test_channels
                else "val" if channel in held_out else "train")
        windows.append({"fold": fold, "codes": codes, "names": names, "variants": size_variants(rows),
                        "scores": scores, "pins": pins, "gold": gold, "claims": claims, "group": window["group"],
                        "session_id": window["session_id"], "start_ms": window["window_start_ms"],
                        "ends": [u["end"] for u in utts], "texts": [u["text"] for u in utts]})
    return windows


def predict(w: dict, params: Params, lag: int | None = 0) -> list[str]:
    states = [*w["codes"], NONE]
    index = {c: i for i, c in enumerate(w["codes"])}
    log_es = np.array([emissions(s, index.get(p), params) for s, p in zip(w["scores"], w["pins"], strict=True)])
    return [states[i] for i in fixed_lag(log_es, transition(len(states), params.stay), lag)]


def score(windows: list[dict], predictor, strict: bool = False) -> dict:
    hit = total = in_catalog_hit = in_catalog = claim_hit = claim_total = claim_cat_hit = claim_cat = 0
    for w in windows:
        pred = predictor(w)
        variants = {} if strict else w["variants"]
        for p, g in zip(pred, w["gold"], strict=True):
            if g in SKIP_GOLD:
                continue
            total += 1
            hit += same_product(p, g, variants)
            if not g.startswith("X"):
                in_catalog += 1
                in_catalog_hit += same_product(p, g, variants)
        for u, product in w["claims"]:
            claim_total += 1
            claim_hit += same_product(pred[u], product, variants)
            if product.startswith("P"):
                claim_cat += 1
                claim_cat_hit += same_product(pred[u], product, variants)
    return {"utt": hit / total, "utt_catalog": in_catalog_hit / in_catalog, "claim": claim_hit / claim_total,
            "claim_catalog": claim_cat_hit / claim_cat, "n_utt": total, "n_claim": claim_total}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    windows = load(args.dev, args.test)
    train = [w for w in windows if w["fold"] == "train"]
    val = [w for w in windows if w["fold"] == "val"]
    dev = [w for w in windows if w["fold"] == "dev"]
    test = [w for w in windows if w["fold"] == "test"]
    print(len(train), "train windows,", len(val), "val windows,", len(dev), "dev windows,", len(test), "test windows")
    best, best_params = -1.0, None
    for stay, pin, lex, none in itertools.product(*GRID.values()):
        params = Params(stay, pin, lex, none)
        value = score(train, lambda w, p=params: predict(w, p))["claim_catalog"]
        if value > best:
            best, best_params = value, params
    print("picked on train:", best_params, round(best, 3))

    def row(name: str, predictor, strict: bool = False) -> None:
        for fold, data in (("train", train), ("val", val), ("dev", dev), ("test", test)):
            if not data:
                continue
            m = score(data, predictor, strict)
            print(f"{name:34}{fold:6} utterance {m['utt']:.3f} (catalog {m['utt_catalog']:.3f})  "
                  f"claim {m['claim']:.3f} (catalog {m['claim_catalog']:.3f})  n={m['n_utt']}/{m['n_claim']}")

    row("pinned card only", lambda w: [p if p in w["codes"] else NONE for p in w["pins"]])
    p = best_params
    row("lexical + HMM, no pin", lambda w: predict(w, Params(p.stay, 0.0, p.lex, p.none)))
    row("pin + HMM, no lexical", lambda w: predict(w, Params(p.stay, p.pin, 0.0, p.none)))
    row("pin + lexical + HMM, online", lambda w: predict(w, p))
    row("  strict, sizes counted wrong", lambda w: predict(w, p), strict=True)
    row("  fixed lag 3 utterances", lambda w: predict(w, p, 3))
    row("  offline (whole window)", lambda w: predict(w, p, None))


if __name__ == "__main__":
    main()
