"""Run the rule engine (liveclaim.rules.engine) over the PhoWhisper transcripts and report how often each
rule fires, per channel group, with the most frequent cue phrases, plus the 10-minute windows densest
in hits (candidates for labeling windows). Precision is unknown until layer A exists: this measures
volume and shows examples to read, nothing more.

    uv run python scripts/rule_probe.py [--transcripts data/transcripts/phowhisper] [--out data/rule_probe]

Examples and windows quote collected speech, so they go to data/ (not committed); stdout has counts
and cue phrases only.
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from liveclaim.rules.engine import RULES, VI_PHAM, match

ARCHIVE = Path("/mnt/d/liveclaim/sessions")
WINDOW_MS = 10 * 60 * 1000
MAX_COMPRESSION = 2.4  # PhoWhisper repetition loops (same cut as scripts/asr_wer.py)


def load_session(transcript: Path) -> tuple[str, list[dict]]:
    sid = transcript.stem
    manifest = json.loads((ARCHIVE / sid / "manifest.json").read_text(encoding="utf-8"))
    session_ms = {}
    for line in (ARCHIVE / sid / "utterances.jsonl").read_text(encoding="utf-8").splitlines():
        u = json.loads(line)
        session_ms[u["utterance_id"]] = u["session_ms"]
    rows = []
    for line in transcript.read_text(encoding="utf-8").splitlines():
        u = json.loads(line)
        if u.get("compression_ratio", 0) > MAX_COMPRESSION or not u.get("text", "").strip():
            continue
        rows.append({**u, "session_ms": session_ms.get(u["utterance_id"], u["start_ms"])})
    return manifest["group"], rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--transcripts", type=Path, default=Path("data/transcripts/phowhisper"))
    ap.add_argument("--out", type=Path, default=Path("data/rule_probe"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    utts, hit_utts, vp_utts = Counter(), Counter(), Counter()
    rule_utts = defaultdict(Counter)  # rule -> group -> utterances with that rule
    cues = defaultdict(Counter)  # rule -> cue phrase -> count
    examples = defaultdict(list)
    windows = defaultdict(lambda: {"utts": 0, "hit": 0, "vi_pham": 0, "rules": set()})
    for transcript in sorted(args.transcripts.glob("*.jsonl")):
        group, rows = load_session(transcript)
        sid = transcript.stem
        for u in rows:
            hits = match(u["text"])
            utts[group] += 1
            w = windows[(sid, group, u["session_ms"] // WINDOW_MS)]
            w["utts"] += 1
            if not hits:
                continue
            hit_utts[group] += 1
            w["hit"] += 1
            w["rules"] |= {h.rule for h in hits}
            if any(h.level == VI_PHAM for h in hits):
                vp_utts[group] += 1
                w["vi_pham"] += 1
            for rule in {h.rule for h in hits}:
                rule_utts[rule][group] += 1
                examples[rule].append((sid, u["session_ms"], u["text"], [h.text for h in hits if h.rule == rule]))
            for h in hits:
                cues[h.rule][h.text] += 1

    groups = ("official", "koc", "seller")
    total = sum(utts.values())
    print(f"{total} utterances from {len(list(args.transcripts.glob('*.jsonl')))} sessions; "
          f"with any hit {sum(hit_utts.values()) / total:.1%}, with a VI_PHAM hit {sum(vp_utts.values()) / total:.1%}")
    print("  per group: " + "  ".join(f"{g} {hit_utts[g] / max(utts[g], 1):.0%} hit / {vp_utts[g] / max(utts[g], 1):.1%} VI_PHAM"
                                       f" ({utts[g]} utts)" for g in groups))
    print(f"\n{'rule':<6}{'level':<11}{'utts':>6}{'%':>7}   " + "  ".join(f"{g:>8}" for g in groups) + "   top cues")
    for rule in RULES:
        n = sum(rule_utts[rule.id].values())
        per_group = "  ".join(f"{rule_utts[rule.id][g] / max(utts[g], 1):>8.1%}" for g in groups)
        top = ", ".join(f"{c} ({k})" for c, k in cues[rule.id].most_common(5))
        print(f"{rule.id:<6}{rule.level:<11}{n:>6}{n / total:>7.1%}   {per_group}   {top}")

    random.seed(363)
    with (args.out / "examples.md").open("w", encoding="utf-8") as f:
        for rule in RULES:
            f.write(f"\n## {rule.id} ({rule.level})\n\n")
            for sid, ms, text, matched in random.sample(examples[rule.id], min(10, len(examples[rule.id]))):
                f.write(f"- `{sid}` {ms // 60000:02d}:{ms // 1000 % 60:02d} [{'; '.join(matched)}] {text}\n")
    ranked = sorted(windows.items(), key=lambda kv: (kv[1]["vi_pham"] * 2 + kv[1]["hit"]) / max(kv[1]["utts"], 1),
                    reverse=True)
    with (args.out / "windows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["session", "group", "window_start_min", "utterances", "with_hit", "with_vi_pham", "rules"])
        for (sid, group, k), v in ranked:
            if v["utts"] >= 40:  # a nearly full 10-minute window
                w.writerow([sid, group, k * 10, v["utts"], v["hit"], v["vi_pham"], " ".join(sorted(v["rules"]))])
    print(f"\nexamples: {args.out / 'examples.md'}; windows ranked by hit density: {args.out / 'windows.csv'}")


if __name__ == "__main__":
    main()
