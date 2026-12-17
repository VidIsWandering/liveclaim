"""Can the VLM catch a misleading pinned card? An offline test of a pin check before it goes in the pipeline.

    uv run python scripts/t3_pin_check.py plan                                  # calls per fold
    uv run python scripts/t3_pin_check.py bound --folds train val dev test      # a perfect VLM, no call made
    uv run python scripts/t3_pin_check.py ask --prompt pin --folds dev val train --deadline 09:30   # resumable
    uv run python scripts/t3_pin_check.py score --prompt pin --folds dev val train
    uv run python scripts/t3_pin_check.py ask --prompt pin --folds test         # once, with the variant chosen

On test, T3 falls from 0.675 (dev) to 0.548, mostly on channels that pin a card other than the product being
presented: the tracker follows the pin (docs/models.md T3), and the VLM is only asked when there is no pin. Here the
VLM is asked about the pinned card too, at most once every 2 minutes of a session, at a claim utterance with a pin
(the pipeline's rate, ASK_EVERY_MS). The answer arrives DELAY seconds after the utterance ends, as in the stack.

Variants, simulated on the online tracker (pin + HMM, the deployed Params):
- base: the deployed tracker, no pin check.
- doubt: when the VLM names another product or NONE, the belief jumps to that answer and the pinned card stops
  counting until the card changes.
- doubt_code: the same, only when the answer is a catalog code (a NONE answer is ignored).

Prompts: `base` is the pipeline's (liveclaim.services.vlm); `pin` adds that the pinned card shown on the video only
tells what is on sale. Answers are cached in data/derived/t3_pin_check.jsonl by key and prompt. Choose the prompt
and variant on dev, val and train; score test once.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).parent))
from t3_eval import load

from liveclaim.dataset.catalog import same_product
from liveclaim.services.vlm import SYSTEM, catalog_lines, parse_answer, request_body
from liveclaim.t3 import ASK_EVERY_MS, NONE, Params, emissions, forward_step, transition

ARCHIVE = Path("/mnt/d/liveclaim/sessions")
CACHE = Path("data/derived/t3_pin_check.jsonl")
LLM = "http://localhost:28090/v1/chat/completions"
DELAY = 60.0  # seconds from the end of the utterance to the answer (46 s median per call, plus the queue)
JUMP = 0.9  # belief on the VLM's answer after a disagreement
PIN_NOTE = (" Thẻ sản phẩm ghim phủ trên video (khung nhỏ có ảnh, giá, nút mua) chỉ cho biết sản phẩm đang được bán, "
            "có thể không phải sản phẩm người bán đang cầm hay đang nói tới; đừng chọn theo thẻ ghim.")
PROMPTS = {"base": SYSTEM, "pin": SYSTEM + PIN_NOTE}
VARIANTS = ("base", "doubt", "doubt_code")


def calls(w: dict) -> list[int]:
    """Utterances the pin check asks about: claim utterances with a pinned catalog card, 2 minutes apart."""
    out, last = [], None
    for u in sorted({u for u, _ in w["claims"]}):
        if w["pins"][u] in w["codes"] and (last is None or (w["ends"][u] - last) * 1000 >= ASK_EVERY_MS):
            out.append(u)
            last = w["ends"][u]
    return out


def key(w: dict, u: int) -> str:
    return f"{w['session_id']}:{w['start_ms']}:{u}"


def frame_of(w: dict, u: int) -> Path | None:
    path = ARCHIVE / w["session_id"] / "keyframes.jsonl"
    if not path.exists():
        return None
    frames = [json.loads(line) for line in path.open(encoding="utf-8")]
    times = np.array([f["session_ms"] for f in frames])
    at = int(np.searchsorted(times, w["start_ms"] + w["ends"][u] * 1000, side="right")) - 1
    return ARCHIVE / w["session_id"] / frames[max(at, 0)]["file"]


def cached() -> dict[tuple[str, str], dict]:
    if not CACHE.exists():
        return {}
    return {(r["key"], r["prompt"]): r for r in map(json.loads, CACHE.open(encoding="utf-8"))}


def ask(windows: list[dict], prompt: str, deadline: dt.datetime | None) -> None:
    done = cached()
    todo = [(w, u) for w in windows for u in calls(w) if (key(w, u), prompt) not in done]
    print(f"{len(todo)} calls to make with prompt {prompt}", flush=True)
    with CACHE.open("a", encoding="utf-8") as f:
        for i, (w, u) in enumerate(todo):
            if deadline and dt.datetime.now() + dt.timedelta(seconds=90) > deadline:
                print("deadline reached, stopping", flush=True)
                return
            frame = frame_of(w, u)
            if frame is None or not frame.exists():
                continue
            catalog = catalog_lines(w["codes"], w["names"])
            body = request_body(frame.read_bytes(), w["texts"][max(0, u - 2):u + 1], catalog)
            body["messages"][0]["content"] = PROMPTS[prompt]
            started = time.time()
            for attempt in range(3):
                try:
                    res = requests.post(LLM, json=body, timeout=600)
                    res.raise_for_status()
                    answer = parse_answer(res.json()["choices"][0]["message"]["content"], [c for c, _ in catalog])
                    break
                except (requests.RequestException, ValueError, KeyError) as e:
                    print(f"call failed ({e}), retry {attempt + 1}", flush=True)
                    time.sleep(30)
            else:
                continue
            row = {"key": key(w, u), "prompt": prompt, "fold": w["fold"], "pin": w["pins"][u], "gold": w["gold"][u],
                   "vlm": answer, "seconds": round(time.time() - started, 1)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i + 1}/{len(todo)} {w['fold']} pin {row['pin']} gold {row['gold']} vlm {answer} "
                  f"{row['seconds']:.0f} s", flush=True)


def simulate(w: dict, answers: dict[int, str], variant: str, params: Params) -> list[str]:
    """The online tracker over a window, with the VLM's answers (utterance -> answer) applied when they arrive."""
    states = [*w["codes"], NONE]
    index = {c: i for i, c in enumerate(w["codes"])}
    trans = transition(len(states), params.stay)
    belief = np.full(len(states), 1 / len(states))
    pending = sorted((w["ends"][u] + DELAY, u, a) for u, a in answers.items()) if variant != "base" else []
    doubted, out = None, []
    for u, (score, pin) in enumerate(zip(w["scores"], w["pins"], strict=True)):
        while pending and pending[0][0] <= w["ends"][u]:
            _, asked, answer = pending.pop(0)
            pinned = w["pins"][asked]
            if answer == pinned or (variant == "doubt_code" and answer not in index):
                continue
            if pin == pinned:
                doubted = pinned
            belief = np.full(len(states), (1 - JUMP) / (len(states) - 1))
            belief[states.index(answer)] = JUMP
        if doubted is not None and pin != doubted:
            doubted = None
        pin_index = index.get(pin) if pin != doubted else None
        belief = forward_step(belief, emissions(score, pin_index, params), trans)
        out.append(states[int(belief.argmax())])
    return out


def score(windows: list[dict], prompt: str, resamples: int = 2000) -> None:
    done = cached()
    params = Params()
    by_fold: dict[str, list] = {}
    asked = answered = 0
    for k, w in enumerate(windows):
        answers = {}
        for u in calls(w):
            asked += 1
            if (key(w, u), prompt) in done:
                answers[u] = done[(key(w, u), prompt)]["vlm"]
                answered += 1
        preds = {v: simulate(w, answers, v, params) for v in VARIANTS}
        for u, product in w["claims"]:
            hits = {v: same_product(preds[v][u], product, w["variants"]) for v in VARIANTS}
            by_fold.setdefault(w["fold"], []).append((k, hits))
    print(f"prompt {prompt}: {answered}/{asked} planned calls answered")
    rows = [r for f in by_fold.values() for r in f]
    for name, part in [*by_fold.items(), ("all", rows)]:
        acc = {v: np.mean([h[v] for _, h in part]) for v in VARIANTS}
        line = f"{name:6} n={len(part):4} " + " ".join(f"{v} {acc[v]:.3f}" for v in VARIANTS)
        rng = random.Random(363)
        for v in VARIANTS[1:]:
            diffs = [h[v] - h["base"] for _, h in part]
            boot = [np.mean([diffs[rng.randrange(len(diffs))] for _ in diffs]) for _ in range(resamples // 4)]
            line += f" | {v}-base {np.mean(diffs):+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]"
        print(line)
    answers = [r for r in done.values() if r["prompt"] == prompt]
    if answers:
        wrong_pin = [r for r in answers if r["pin"] != r["gold"]]
        right_pin = [r for r in answers if r["pin"] == r["gold"]]
        print(f"answers: {len(answers)}; pin wrong {len(wrong_pin)}: VLM disagrees {np.mean([r['vlm'] != r['pin'] for r in wrong_pin]) if wrong_pin else 0:.2f}, "
              f"names gold {np.mean([r['vlm'] == r['gold'] for r in wrong_pin]) if wrong_pin else 0:.2f}; "
              f"pin right {len(right_pin)}: VLM disagrees {np.mean([r['vlm'] != r['pin'] for r in right_pin]) if right_pin else 0:.2f}; "
              f"median {np.median([r['seconds'] for r in answers]):.0f} s per call")


def bound(windows: list[dict]) -> None:
    """Upper bound: a VLM that always names the gold product (NONE outside the catalog), by call rate and delay."""
    global ASK_EVERY_MS, DELAY
    rate, delay = ASK_EVERY_MS, DELAY
    params = Params()
    folds = sorted({w["fold"] for w in windows}, key=["train", "val", "dev", "test"].index)
    for every in (120, 60, 30):
        for late in (60.0, 10.0, 0.0):
            ASK_EVERY_MS, DELAY = every * 1000, late
            cells = []
            for fold in folds:
                hits = {v: [] for v in ("base", "doubt")}
                n_calls = 0
                for w in [w for w in windows if w["fold"] == fold]:
                    asked = calls(w)
                    n_calls += len(asked)
                    gold = {u: w["gold"][u] if w["gold"][u] in w["codes"] else NONE for u in asked}
                    for v in hits:
                        pred = simulate(w, gold, v, params)
                        hits[v] += [same_product(pred[u], p, w["variants"]) for u, p in w["claims"]]
                cells.append(f"{fold} {np.mean(hits['base']):.3f} -> {np.mean(hits['doubt']):.3f} ({n_calls} calls)")
            print(f"every {every:3} s, answer after {late:2.0f} s | " + " | ".join(cells))
    ASK_EVERY_MS, DELAY = rate, delay


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "bound", "ask", "score"])
    ap.add_argument("--prompt", choices=list(PROMPTS), default="pin")
    ap.add_argument("--folds", nargs="+", default=["dev", "val", "train"])
    ap.add_argument("--deadline", help="HH:MM; no call starts after it")
    ap.add_argument("--delay", type=float, default=60.0, help="score: seconds until an answer counts")
    args = ap.parse_args()
    globals()["DELAY"] = args.delay
    windows = [w for w in load(True, "test" in args.folds) if w["fold"] in args.folds]
    windows.sort(key=lambda w: args.folds.index(w["fold"]))  # the first fold named is asked first
    if args.command == "plan":
        for fold in args.folds:
            part = [w for w in windows if w["fold"] == fold]
            print(f"{fold}: {len(part)} windows, {sum(len(calls(w)) for w in part)} calls")
    elif args.command == "bound":
        bound(windows)
    elif args.command == "ask":
        deadline = None
        if args.deadline:
            hour, minute = map(int, args.deadline.split(":"))
            deadline = dt.datetime.now().replace(hour=hour, minute=minute, second=0, microsecond=0)
            if deadline < dt.datetime.now():
                deadline += dt.timedelta(days=1)
        ask(windows, args.prompt, deadline)
    else:
        score(windows, args.prompt)


if __name__ == "__main__":
    main()
