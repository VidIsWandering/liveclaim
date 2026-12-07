"""Does the speech-product matcher (kaggle/t3/train.py) fix wrong pinned cards? HMM variants on its scores.

    uv run python scripts/t3_match_eval.py [--model multilingual-e5-small] [--test]

Train and val use the matcher's out-of-fold scores (data/t3/t3/scores_oof_<model>.jsonl), so weights are picked on
scores of channels the matcher did not train on; dev uses the final model's scores (scores_dev_<model>.jsonl); test,
only with --test, scores written by `--score-test` from the int8 model on this machine. Variants:
- the pipeline's tracker (pin + HMM, `Params()`);
- matcher alone (top-1 of its scores, no pin, no HMM);
- matcher added to the HMM's emissions with a weight;
- the same with a "stale pin" state: each product state is split in two, one where the pinned card is evidence and
  one where it is not; the tracker moves to the second slowly when speech keeps pointing elsewhere, and a new card
  puts it back on the first.
Weights are picked on train+val by claim accuracy on catalog products, the criterion of scripts/t3_eval.py.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from t3_eval import load, predict, score

from liveclaim.t3 import NONE, Params, emissions, fixed_lag, transition

RUN = Path("data/t3/t3")
SCALE = 20.0  # the training temperature (kaggle/t3/train.py)
BASE = Params()


def read_scores(path: Path) -> dict[str, np.ndarray]:
    out = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            out[row["id"]] = np.array([[np.nan if x is None else x for x in r] for r in row["scores"]], dtype=float)
    return out


def match_terms(s: np.ndarray) -> np.ndarray:
    """Log-softmax of the matcher over named products; unnamed ones get the mean, so they gain nothing."""
    z = SCALE * s
    named = ~np.isnan(z)
    out = np.zeros_like(z)
    for t in range(len(z)):
        row = z[t, named[t]]
        if row.size < 2:
            continue
        lp = row - np.logaddexp.reduce(row)
        out[t, named[t]] = lp
        out[t, ~named[t]] = lp.mean()
    return out


def base_log_es(w: dict, p: Params, weight: float, with_pin: bool) -> np.ndarray:
    index = {c: i for i, c in enumerate(w["codes"])}
    log_es = np.array([emissions(s, index.get(q) if with_pin else None, p)
                       for s, q in zip(w["scores"], w["pins"], strict=True)])
    if weight and w.get("match") is not None:
        log_es[:, :-1] += weight * w["match"]
    return log_es


def predict_additive(w: dict, p: Params, weight: float) -> list[str]:
    states = [*w["codes"], NONE]
    log_es = base_log_es(w, p, weight, True)
    return [states[i] for i in fixed_lag(log_es, transition(len(states), p.stay), 0)]


def predict_stale(w: dict, p: Params, weight: float, go_stale: float, back: float) -> list[str]:
    """Online forward over (product, pin is evidence / pin is stale)."""
    states = [*w["codes"], NONE]
    n = len(states)
    index = {c: i for i, c in enumerate(w["codes"])}
    trans = transition(n, p.stay)
    stale = np.array([[1 - go_stale, go_stale], [back, 1 - back]])
    log_es = base_log_es(w, p, weight, False)
    belief = np.column_stack([np.full(n, 0.8 / n), np.full(n, 0.2 / n)])
    out, last_pin = [], None
    for t, code in enumerate(w["pins"]):
        pin = index.get(code)
        prior = (trans.T @ belief) @ stale
        if pin is not None and code != last_pin:  # a new card: the seller is pinning, so the card is evidence
            mass = prior.sum(1)
            prior = np.column_stack([mass * (1 - go_stale), mass * go_stale])
        last_pin = code
        log_e = np.repeat(log_es[t][:, None], 2, 1)
        if pin is not None:
            log_e[pin, 0] += p.pin
        post = prior * np.exp(log_e - log_e.max())
        belief = post / post.sum()
        out.append(states[int(belief.sum(1).argmax())])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="multilingual-e5-small")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    scores = {**read_scores(RUN / f"scores_oof_{args.model}.jsonl"), **read_scores(RUN / f"scores_dev_{args.model}.jsonl")}
    if args.test:
        scores.update(read_scores(RUN / f"scores_test_{args.model}.jsonl"))
    windows = load(dev=True, test=args.test)
    for w in windows:
        s = scores.get(f"{w['session_id']}_{w['start_ms']}")
        w["match"] = match_terms(s) if s is not None else None
    missing = [w["session_id"] for w in windows if w["match"] is None]
    if missing:
        print("no matcher scores for", len(missing), "windows:", sorted(set(missing))[:5])
    fit = [w for w in windows if w["fold"] in ("train", "val")]
    folds = {"train+val (out of fold)": fit, "dev": [w for w in windows if w["fold"] == "dev"],
             "test": [w for w in windows if w["fold"] == "test"]}

    def row(name: str, predictor) -> None:
        for fold, data in folds.items():
            if data:
                m = score(data, predictor)
                print(f"{name:44}{fold:24} utterance {m['utt']:.3f} (catalog {m['utt_catalog']:.3f})  "
                      f"claim {m['claim']:.3f} (catalog {m['claim_catalog']:.3f})  n={m['n_utt']}/{m['n_claim']}")

    def pick(grid: dict, make) -> tuple:
        best, arg = -1.0, None
        for values in itertools.product(*grid.values()):
            value = score(fit, make(*values))["claim_catalog"]
            if value > best:
                best, arg = value, values
        print("  picked", dict(zip(grid, arg, strict=True)), round(best, 3))
        return arg

    def matcher_only(w: dict) -> list[str]:
        if w["match"] is None:
            return [NONE] * len(w["gold"])
        return [w["codes"][int(i)] for i in w["match"].argmax(1)]

    row("pipeline tracker (pin + HMM)", lambda w: predict(w, BASE))
    row("pinned card only", lambda w: [q if q in w["codes"] else NONE for q in w["pins"]])
    row("matcher alone", matcher_only)
    stay, pin, weight = pick({"stay": (0.9, 0.95, 0.98), "pin": (1.0, 2.0, 4.0), "weight": (0.0, 0.25, 0.5, 1.0, 2.0)},
                             lambda s, q, m: lambda w: predict_additive(w, Params(s, q, BASE.lex, BASE.none), m))
    row("pin + matcher + HMM", lambda w: predict_additive(w, Params(stay, pin, BASE.lex, BASE.none), weight))
    grid = {"stay": (0.9, 0.95, 0.98), "pin": (2.0, 4.0, 6.0), "weight": (0.25, 0.5, 1.0, 2.0),
            "go_stale": (0.01, 0.03, 0.1), "back": (0.01, 0.05, 0.2)}
    s, q, m, g, b = pick(grid, lambda s, q, m, g, b: lambda w: predict_stale(w, Params(s, q, BASE.lex, BASE.none), m, g, b))
    row("pin + matcher + HMM with stale-pin state", lambda w: predict_stale(w, Params(s, q, BASE.lex, BASE.none), m, g, b))


if __name__ == "__main__":
    main()
