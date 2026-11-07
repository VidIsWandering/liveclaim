"""Does the keyframe help T3? SigLIP2 image signals on the layer B windows, against the pin + HMM baseline.

    uv run python scripts/t3_image.py

Each utterance gets the last keyframe before it ends (one every 5 s) and two scores per catalog product:
- names: cosine of the frame with the product's name, zero-shot (the catalog has names but no photos);
- pinned: cosine with the mean of earlier frames of the window taken while that product's card was pinned.
Frames are centred on the running mean of the window's frames first, so the seller's room and face, which are in
every frame, do not dominate. Each score is standardised across the catalog and added to the HMM's log emission
with a weight picked on the train fold, the same folds as scripts/t3_eval.py. Embeddings are cached in
data/derived/t3_image/.
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from t3_eval import load, score

from liveclaim.t3 import NONE, Params, emissions, fixed_lag, transition
from liveclaim.vision import Siglip, product_text

ARCHIVE = Path("/mnt/d/liveclaim/sessions")
MODEL = Path("models/siglip2")
CACHE = Path("data/derived/t3_image")
BASE = Params()  # the parameters the pipeline runs with
WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0)


def embed(model: Siglip | None, w: dict) -> dict:
    """Frame embedding of each utterance's keyframe, and the catalog names' embeddings, cached per window."""
    cache = CACHE / f"{w['session_id']}_{w['start_ms']}.npz"
    rows = [json.loads(line) for line in (ARCHIVE / w["session_id"] / "keyframes.jsonl").open(encoding="utf-8")]
    times = np.array([r["session_ms"] for r in rows])
    at = np.clip(np.searchsorted(times, w["start_ms"] + np.array(w["ends"]) * 1000, side="right") - 1, 0, None)
    needed = sorted(set(at.tolist()))
    if not cache.exists():
        model = model or Siglip(MODEL, threads=4)
        frames = model.images([Image.open(ARCHIVE / w["session_id"] / rows[i]["file"]) for i in needed])
        names = model.texts([product_text(n) for n in w["names"]])
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cache, frames=frames, names=names, needed=np.array(needed))
    data = np.load(cache)
    row = {f: i for i, f in enumerate(data["needed"].tolist())}
    return {"frames": data["frames"][[row[f] for f in at.tolist()]], "names": data["names"]}


def standardise(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-6)


def signals(w: dict, emb: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per utterance and product: the name score and the pinned-frames score, both online (past frames only)."""
    frames, names = emb["frames"], emb["names"]
    n_products = len(w["codes"])
    index = {c: i for i, c in enumerate(w["codes"])}
    name_s = np.zeros((len(frames), n_products))
    pin_s = np.zeros((len(frames), n_products))
    total = np.zeros(frames.shape[1])
    sums = np.zeros((n_products, frames.shape[1]))
    counts = np.zeros(n_products)
    for u, frame in enumerate(frames):
        total += frame
        centred = frame - total / (u + 1)
        name_s[u] = standardise(frame @ names.T)
        seen = counts > 0
        if seen.sum() >= 2:
            protos = sums[seen] / counts[seen, None]
            sim = protos @ centred / (np.linalg.norm(protos, axis=1) * np.linalg.norm(centred) + 1e-9)
            pin_s[u, seen] = standardise(sim)
        p = index.get(w["pins"][u])
        if p is not None:
            sums[p] += centred
            counts[p] += 1
    return name_s, pin_s


def predict(w: dict, params: Params, extra: np.ndarray) -> list[str]:
    states = [*w["codes"], NONE]
    index = {c: i for i, c in enumerate(w["codes"])}
    log_es = np.array([emissions(s, index.get(p), params) for s, p in zip(w["scores"], w["pins"], strict=True)])
    log_es[:, :-1] += extra
    return [states[i] for i in fixed_lag(log_es, transition(len(states), params.stay), 0)]


def main() -> None:
    windows = [w for w in load() if (ARCHIVE / w["session_id"] / "keyframes.jsonl").exists()]
    model = None if all((CACHE / f"{w['session_id']}_{w['start_ms']}.npz").exists() for w in windows) \
        else Siglip(MODEL, threads=4)
    for w in windows:
        w["name_s"], w["pin_s"] = signals(w, embed(model, w))
    train = [w for w in windows if w["fold"] == "train"]
    val = [w for w in windows if w["fold"] == "val"]
    print(len(train), "train windows,", len(val), "val windows")

    def run(params: Params, wn: float, wp: float):
        return lambda w: predict(w, params, wn * w["name_s"] + wp * w["pin_s"])

    def pick(params: Params, names: bool, pinned: bool) -> tuple[float, float]:
        grid = itertools.product(WEIGHTS if names else (0.0,), WEIGHTS if pinned else (0.0,))
        return max(grid, key=lambda g: score(train, run(params, *g))["claim_catalog"])

    def row(name: str, predictor) -> None:
        for fold, data in (("train", train), ("val", val)):
            m = score(data, predictor)
            print(f"{name:40}{fold:6} utterance {m['utt']:.3f} (catalog {m['utt_catalog']:.3f})  "
                  f"claim {m['claim']:.3f} (catalog {m['claim_catalog']:.3f})  n={m['n_utt']}/{m['n_claim']}")

    no_pin = Params(BASE.stay, 0.0, BASE.lex, BASE.none)
    row("pin + HMM (deployed)", run(BASE, 0.0, 0.0))
    for label, params, names, pinned in (("+ names", BASE, True, False), ("+ pinned frames", BASE, False, True),
                                         ("+ both", BASE, True, True), ("names only, no pin", no_pin, True, False)):
        wn, wp = pick(params, names, pinned)
        row(f"{label} (names {wn}, pinned {wp})", run(params, wn, wp))
    hits = sum(int(np.argmax(w["name_s"][u]) == w["codes"].index(g)) for w in windows
               for u, g in enumerate(w["gold"]) if g in w["codes"])
    total = sum(g in w["codes"] for w in windows for g in w["gold"])
    print(f"name top-1 alone on utterances with a catalog product: {hits / total:.3f} (chance about "
          f"{np.mean([1 / len(w['codes']) for w in windows]):.3f})")


if __name__ == "__main__":
    main()
