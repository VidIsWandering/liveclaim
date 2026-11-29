"""Merge proposed labels written as JSON lines into <batch>/claude_labels.json and check them.

    uv run python scripts/merge_proposals.py data/labeling/main/b00 [--window 1] [--annotator "Claude Sonnet, 2026-10-19, guideline v2"]

A proposer appends small chunks to <batch>/proposals_w<window>.jsonl instead of writing one large
file (on 19/10 a single large answer hit the 128k output-token cap twice). Each line is one of:

    {"window": 1, "u": 18, "spans": [{"text": "...", "aspect": "...", "risk": "...", "rules": [...],
                                      "product": "P03", "flags": [], "why": "...", "refs": [...]}]}
    {"window": 1, "u": 3, "skip": "KEU_GOI", "note": "optional"}
    {"window": 1, "segments": [["00:00", "02:44", "NONE", "reason"], ...]}
    {"window": 1, "finding": "a question about the guideline"}
    {"window": 1, "catalog": {"code": "X01", "domain": "skincare", "name": "...", "why": "..."}}
        (HD1.1: a product the seller introduces that is not in the catalog; X01, X02… per window)

For a window and utterance (or catalog code) the last line wins, so a correction is appended, never edited in place.
The skip codes come from the pilot file. Problems found by the review page's checks are printed;
the exit status is 1 while there are problems. "repeat:" lines list words labeled elsewhere in the
window that occur again with no span; they are hints for the proposer and do not block OK.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from labeling_review import unlabeled_repeats, validate

PILOT = Path("data/labeling/pilot/claude_labels.json")
EXTRA_SKIP_CODES = {  # added for the main round (guideline v2)
    "NGOAI_PHAM_VI": ["Câu trong đoạn sản phẩm ngoài phạm vi (OUT_OF_DOMAIN): không gán lớp A", "HD1.2"],
    "NGOAI_LE": ["Chuyện ngoài lề, trả lời người xem về việc khác, không nói về sản phẩm", "HD2.1"],
}


def merge(batch: Path, annotator: str, only: str | None = None, prefix: str = "proposals",
          by: str = "Claude Sonnet") -> tuple[dict, list[str]]:
    """<prefix>_w<k>.jsonl of every window -> labels; scripts/labeling_test.py reads the owner's hand_w<k>.jsonl."""
    windows = json.loads((batch / "windows.json").read_text(encoding="utf-8"))
    codes = json.loads(PILOT.read_text(encoding="utf-8"))["skip_codes"] | EXTRA_SKIP_CODES
    labels = {"annotator": annotator, "skip_codes": codes,
              "windows": {}, "findings": []}
    errors = []
    for w in windows:
        k = str(w["window"])
        decisions, segments, catalog = {}, [], {}
        path = batch / f"{prefix}_w{k}.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name} line {n}: not JSON ({exc.msg})")
                continue
            if "segments" in r:
                segments = r["segments"]
            elif "catalog" in r and r["catalog"].get("deleted"):
                catalog.pop(r["catalog"].get("code"), None)
            elif "catalog" in r:
                catalog[r["catalog"].get("code")] = r["catalog"] | {"by": by}
            elif "finding" in r:
                labels["findings"].append({"id": f"Q{len(labels['findings']) + 1}", "text": f"W{k}: {r['finding']}"})
            elif isinstance(r.get("u"), int):
                decisions[r["u"]] = r
            else:
                errors.append(f"{path.name} line {n}: no u, segments, catalog or finding")
        spans, skips, notes = [], {}, {}
        for u in sorted(decisions):
            r = decisions[u]
            if r.get("spans"):
                spans += [{"u": u, **s} for s in r["spans"]]
            elif r.get("skip"):
                skips[str(u)] = r["skip"]
                if r.get("note"):
                    notes[str(u)] = r["note"]
        labels["windows"][k] = {"segments": segments, "spans": spans, "skips": skips, "skip_notes": notes,
                                "catalog_add": list(catalog.values())}
    checked = [w for w in windows if only is None or str(w["window"]) == only]
    return labels, [e for e in errors if only is None or e.startswith(f"{prefix}_w{only}.")] + validate(checked, labels)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("batch", type=Path)
    ap.add_argument("--annotator", default="Claude Sonnet, guideline v2")
    ap.add_argument("--window", help="check only this window (a proposer working on one window)")
    args = ap.parse_args()
    labels, problems = merge(args.batch, args.annotator, args.window)
    (args.batch / "claude_labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
    for w, lab in labels["windows"].items():
        print(f"W{w}: {len(lab['spans'])} spans, {len(lab['skips'])} skipped, {len(lab['segments'])} segments")
    windows = json.loads((args.batch / "windows.json").read_text(encoding="utf-8"))
    for w in windows:
        k = str(w["window"])
        if args.window in (None, k):
            for u, s in unlabeled_repeats(w, labels["windows"][k]):
                print(f'repeat: W{k} u{u}: «{s["text"]}» has no span here '
                      f'(u{s["u"]}: {s["aspect"]} {s["risk"]} {"+".join(s["rules"])} {s["product"]})')
    for p in problems:
        print("problem:", p)
    print("OK" if not problems else f"{len(problems)} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
