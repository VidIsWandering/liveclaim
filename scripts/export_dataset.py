"""Export the ViLiveClaim annotations as a self-contained release folder.

    uv run python scripts/export_dataset.py OUT_DIR

Writes, under OUT_DIR:
  layer_ab.jsonl      one line per labeled 10-minute window: the window (utterances, catalog, pinned cards)
                      and its reviewed labels (claim spans with aspect, risk, rule, product; product segments)
  layer_c.jsonl       one line per sampled comment: intent and product, with where the label came from
  layer_d.jsonl       one line per hand-corrected utterance (the last saved correction)
  transcripts/        PhoWhisper-large transcript of every session, one utterance per line
  catalogs/           product catalog of every session (codes P01, P02... as used in the labels)
  window_audio/       audio of each labeled window (the `audio` field of layer_ab.jsonl)
  README.md           the release description (dataset/RELEASE.md)
  guideline/          the full annotation guideline, in Vietnamese
  split.json, windows.json, layer_d_segments.json   channel split and sampling registries

Media (audio, keyframes, evidence video, comments and shopping events) stay in the per-session archive folders;
the release README describes that layout. Labels are the same files the evaluation scripts read.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import layer_c

from liveclaim.dataset.claims import load_eval, load_windows

DATA = Path("data")
REGISTRY = Path("dataset")


def write_jsonl(path: Path, rows: list[dict]) -> int:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def layer_ab() -> list[dict]:
    rows = []
    groups = [("train", load_windows())] + [(fold, load_eval(fold)[0]) for fold in ("dev", "test")]
    for fold, pairs in groups:
        for window, labels in pairs:
            rows.append({"split": window.get("split", fold), "window": window, "labels": labels})
    return rows


def layer_c_rows() -> list[dict]:
    items, props, audits, saved = layer_c.load_items(), layer_c.proposals(), layer_c.audits(), layer_c.saved()
    dropped = layer_c.dropped()
    rows = []
    for r in items:
        if r["id"] in dropped:
            continue
        ref, source = saved.get(r["id"]), "owner_reviewed"
        if ref is None and r["split"] != "test":
            ref, source = audits.get(r["id"]), "llm_audited"
            if ref is None:
                ref, source = props.get(r["id"]), "llm_proposed"
        if ref is None:
            continue
        rows.append({
            "id": r["id"], "session_id": r["session_id"], "channel": r["channel"], "group": r["group"],
            "split": r["split"], "t_ms": r["t_ms"], "text": r["text"], "copies": len(r["copies"]),
            "intent": ref["intent"], "product": ref.get("product"), "unsure": bool(ref.get("unsure")),
            "label_source": source,
        })
    return rows


def layer_d_rows(channel_split: dict[str, str]) -> list[dict]:
    last: dict[str, dict] = {}
    for line in (DATA / "labeling/layer_d/corrections.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        last[row["utterance_id"]] = row
    rows = []
    for uid, row in sorted(last.items()):
        if not row.get("done") or row.get("unclear"):
            continue
        session = uid.rsplit("_u", 1)[0]
        rows.append({"utterance_id": uid, "session_id": session,
                     "split": channel_split.get(session.split("_")[0]), "text": row["text"]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    split = json.loads((REGISTRY / "split.json").read_text(encoding="utf-8"))
    channel_split = {c["code"]: c["split"] for c in split["channels"] if c.get("split")}

    n_ab = write_jsonl(out / "layer_ab.jsonl", layer_ab())
    n_c = write_jsonl(out / "layer_c.jsonl", layer_c_rows())
    n_d = write_jsonl(out / "layer_d.jsonl", layer_d_rows(channel_split))

    for name, target in (("split.json", "split.json"), ("windows.json", "windows.json"),
                         ("layer_d.json", "layer_d_segments.json")):
        shutil.copy2(REGISTRY / name, out / target)
    shutil.copy2(REGISTRY / "RELEASE.md", out / "README.md")
    guideline = Path("docs/annotation-guideline.md")
    if guideline.exists():
        (out / "guideline").mkdir(exist_ok=True)
        shutil.copy2(guideline, out / "guideline" / guideline.name)
    for src, dst in ((DATA / "transcripts/phowhisper", out / "transcripts"),
                     (DATA / "derived/catalog", out / "catalogs"),
                     (DATA / "labeling/audio", out / "window_audio")):
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    print(f"layer A/B windows {n_ab}, layer C comments {n_c}, layer D utterances {n_d}")
    print(f"transcripts {len(list((out / 'transcripts').glob('*.jsonl')))}, "
          f"catalogs {len(list((out / 'catalogs').glob('*.json')))}")


if __name__ == "__main__":
    main()
