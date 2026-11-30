"""Export reviewed layer A labels as word-level examples for T2 (docs/03-ai.md).

    uv run python -m liveclaim.dataset.claims --out data/kaggle/t2_input/claims.jsonl

One line per usable utterance: the normalized words, the claim spans as word ranges with aspect and
risk, and the two utterances before it inside the window as context. Utterances skipped as
hallucination or unreadable are left out (docs/02-du-lieu.md §5.2). Reasons, rules and product codes
stay behind: T2 does not need them, and this file is what leaves the machine for Kaggle.

Train channels are split into `train` and `val` folds by channel, so that a baseline can be judged
on unseen channels before the dev set is labeled. Dev and test channels are never read from the
train batches; a batch directory holding dev windows contributes them with fold `dev`.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import unicodedata
from pathlib import Path

from liveclaim.text import normalize, word_span

LABELS = Path("data/labeling")
SPLIT = Path("dataset/split.json")
DROPPED_SKIPS = {"AO_GIAC", "KHONG_RO"}
CONTEXT = 2
VAL_PER_GROUP = {"official": 2, "koc": 3, "seller": 2}
SEED = 363


def skip_map(skips: dict) -> dict[int, str]:
    out: dict[int, str] = {}
    for rng, code in skips.items():
        a, _, b = str(rng).partition("-")
        for i in range(int(a), int(b or a) + 1):
            out[i] = code
    return out


def locate(text: str, span: dict) -> int:
    """Start of the span; "nth" (1-based) picks a later occurrence, as in the labeling tools."""
    start = -1
    for _ in range(span.get("nth", 1)):
        start = text.find(span["text"], start + 1)
        if start < 0:
            raise ValueError(f"«{span['text']}» not found")
    return start


def window_examples(window: dict, labels: dict) -> tuple[list[dict], collections.Counter]:
    """Word-level examples of one labeled window."""
    stats: collections.Counter = collections.Counter()
    skips = skip_map(labels.get("skips", {}))
    by_utt: dict[int, list[dict]] = collections.defaultdict(list)
    for span in labels["spans"]:
        by_utt[span["u"]].append(span)
    normalized = [normalize(u["text"]) for u in window["utterances"]]
    examples = []
    for i, utt in enumerate(window["utterances"]):
        if skips.get(i) in DROPPED_SKIPS:
            stats["dropped_utterances"] += 1
            continue
        words, owner = normalized[i]
        if not words:
            stats["empty_utterances"] += 1
            continue
        text = unicodedata.normalize("NFC", utt["text"])
        spans = []
        for span in by_utt.get(i, []):
            target = unicodedata.normalize("NFC", span["text"])
            start = locate(text, {**span, "text": target})
            rng = word_span(owner, start, start + len(target))
            if rng is None:
                stats["spans_without_words"] += 1
                continue
            spans.append([rng[0], rng[1], span["aspect"], span["risk"]])
            stats["spans"] += 1
        examples.append({"id": utt["utterance_id"], "session": window["session_id"],
                         "group": window["group"], "words": words, "spans": spans,
                         "context": [normalized[j][0] for j in range(max(0, i - CONTEXT), i)]})
    return examples, stats


def val_channels(split: dict, labeled: set[str]) -> set[str]:
    """Train channels held out for validation, a fixed random draw per group."""
    rng = random.Random(SEED)
    picked: set[str] = set()
    for group, count in VAL_PER_GROUP.items():
        pool = sorted(c["code"] for c in split["channels"]
                      if c["split"] == "train" and c["group"] == group and c["code"] in labeled)
        picked |= set(rng.sample(pool, count))
    return picked


def load_windows(labels_root: Path = LABELS, pattern: str = "b*", reviewed: bool = True) -> list[tuple[dict, dict]]:
    """(window, labels) of every reviewed train batch, plus the kept pilot window (CH23).

    `pattern="d*"` reads the dev batches instead; `reviewed=False` also takes batches the owner has not reviewed
    yet (their audited labels), for provisional numbers only."""
    pairs = []
    for batch in sorted((labels_root / "main").glob(pattern)):
        if not (batch / "audited_labels.json").exists() or (reviewed and not (batch / "review_user.txt").exists()):
            continue
        windows = json.loads((batch / "windows.json").read_text(encoding="utf-8"))
        audited = json.loads((batch / "audited_labels.json").read_text(encoding="utf-8"))
        pairs += [(w, audited["windows"][str(w["window"])]) for w in windows]
    if pattern != "b*":
        return pairs
    pilot = labels_root / "pilot"
    windows = json.loads((pilot / "windows.json").read_text(encoding="utf-8"))
    labels = json.loads((pilot / "claude_labels.json").read_text(encoding="utf-8"))
    pairs += [(w, labels["windows"][str(w["window"])]) for w in windows
              if w["session_id"].startswith("CH23_")]
    return pairs


def load_eval(fold: str, labels_root: Path = LABELS) -> tuple[list[tuple[dict, dict]], list[str]]:
    """(window, labels) of the dev or test batches, and the names of the batches the owner has not reviewed yet.

    Dev also takes unreviewed batches (provisional numbers, as before the dev review). Test takes only reviewed
    batches (`tNN/review_user.txt`), so no test number is ever computed on labels the owner has not seen."""
    pattern = {"dev": "d*", "test": "t0*"}[fold]
    batches = [p for p in sorted((labels_root / "main").glob(pattern)) if (p / "audited_labels.json").exists()]
    unreviewed = [p.name for p in batches if not (p / "review_user.txt").exists()]
    return load_windows(labels_root, pattern, reviewed=fold == "test"), unreviewed


def export(out: Path) -> collections.Counter:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    fold_of = {c["code"]: c["split"] for c in split["channels"]}
    pairs = load_windows()
    labeled = {w["session_id"].split("_")[0] for w, _ in pairs}
    held_out = val_channels(split, labeled)
    stats: collections.Counter = collections.Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for window, labels in pairs:
            channel = window["session_id"].split("_")[0]
            fold = fold_of[channel]
            if fold == "test":
                sys.exit(f"{window['window_id']}: test channel in the labeled batches")
            if fold == "train" and channel in held_out:
                fold = "val"
            examples, window_stats = window_examples(window, labels)
            stats.update(window_stats)
            stats[f"utterances_{fold}"] += len(examples)
            stats[f"spans_{fold}"] += sum(len(e["spans"]) for e in examples)
            for e in examples:
                f.write(json.dumps({**e, "channel": channel, "fold": fold}, ensure_ascii=False) + "\n")
    print("val channels:", ", ".join(sorted(held_out)))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("data/kaggle/t2_input/claims.jsonl"))
    print(dict(export(ap.parse_args().out)))


if __name__ == "__main__":
    main()
