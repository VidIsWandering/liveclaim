"""Quality audit of finished, post-processed sessions: is every piece there and consistent?

    uv run python -m liveclaim.collector.audit data/staging [/mnt/d/liveclaim/sessions]

Per session: recorded vs expected duration, gaps between video parts, audio level, speech share
and utterance lengths, keyframes per minute, events per minute, and whether event and utterance
timestamps fall inside the session. Flags anything that would hurt labeling or replay.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics
import subprocess
from itertools import pairwise
from pathlib import Path

SILENT_DB = -50.0  # mean volume below this means the audio track is effectively empty


def mean_volume_db(audio: Path) -> float | None:
    out = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(audio), "-af", "volumedetect",
                          "-f", "null", "-"], capture_output=True, text=True, check=False).stderr
    m = re.search(r"mean_volume: (-?[\d.]+) dB", out)
    return float(m.group(1)) if m else None


def audit_session(d: Path) -> tuple[dict, list[str]]:
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    flags = []
    dur_s = m["duration_s"]
    video_s = sum(p["duration_s"] for p in m["video_parts"])
    if video_s < 0.95 * dur_s - 30:
        flags.append(f"video covers {video_s / 60:.0f} of {dur_s / 60:.0f} min")
    parts = sorted(m["video_parts"], key=lambda p: p["started_ms"])
    gaps = [(b["started_ms"] - (a["started_ms"] + a["duration_s"] * 1000)) / 1000 for a, b in pairwise(parts)]
    if any(g > 30 for g in gaps):
        flags.append(f"gaps between video parts: {[round(g) for g in gaps if g > 30]} s")
    # Media time lost against the wall clock while a part was recording (stream arriving slower than
    # real time): utterances and keyframes then sit that much earlier than the events around them.
    # Measured per part, not against duration_s, which also counts closing the websocket after the video;
    # the worst part counts, since every part is anchored at its own wall-clock start.
    lag = max(((p["ended_ms"] - p["started_ms"]) / 1000 - p["duration_s"] for p in parts if p.get("ended_ms")), default=0)
    if lag > 30:
        flags.append(f"video {lag:.0f} s behind the wall clock (media and events drift apart)")

    row = {"session": m["session_id"], "group": m["group"], "min": round(dur_s / 60), "end": m["end_reason"],
           "parts": len(parts)}
    events = m["events"]
    row["ev/min"] = round(events["count"] / max(dur_s / 60, 1))
    row["cmt/min"] = round(events["by_method"].get("WebcastChatMessage", 0) / max(dur_s / 60, 1), 1)

    recv = []
    with gzip.open(d / "events.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            recv.append(json.loads(line)["recv_ms"] - m["started_ms"])
    if recv and (min(recv) < -5_000 or max(recv) > dur_s * 1000 + 60_000):
        flags.append(f"event times outside session: {min(recv) / 1000:.0f}..{max(recv) / 1000:.0f} s")
    if dur_s > 600 and recv and max(b - a for a, b in zip([0, *sorted(recv)], sorted(recv))) > 300_000:
        flags.append("a gap of more than 5 min without any event")

    processed = d / "processed.json"
    if processed.exists():
        utt = [json.loads(x) for x in (d / "utterances.jsonl").read_text().splitlines() if x.strip()]
        lengths = [u["duration_ms"] / 1000 for u in utt]
        row["utts"] = len(utt)
        row["speech%"] = round(100 * sum(lengths) / max(video_s, 1))
        row["utt s"] = f"{min(lengths):.0f}-{statistics.median(lengths):.0f}-{max(lengths):.0f}" if lengths else "-"
        if utt and max(u["session_ms"] + u["duration_ms"] for u in utt) > dur_s * 1000 + 60_000:
            flags.append("utterances beyond session end")
        if lengths and max(lengths) > 15.5:
            flags.append(f"utterance longer than 15 s ({max(lengths):.0f} s)")
        kf = len(list((d / "keyframes").glob("*.jpg"))) if (d / "keyframes").exists() else 0
        row["kf/min"] = round(kf / max(video_s / 60, 1), 1)
        vols = [v for p in sorted(d.glob("audio16k_*.flac")) if (v := mean_volume_db(p)) is not None]
        row["vol dB"] = round(min(vols)) if vols else None
        if vols and min(vols) < SILENT_DB:
            flags.append(f"audio nearly silent ({min(vols):.0f} dB)")
        if row["speech%"] < 30:
            flags.append(f"little speech detected ({row['speech%']}%)")
    else:
        flags.append("not post-processed")
    return row, flags


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("roots", nargs="+", type=Path)
    args = ap.parse_args()
    sessions = sorted({m.parent for r in args.roots for m in r.glob("*/manifest.json")}, key=lambda p: p.name)
    cols = ["session", "group", "min", "end", "parts", "ev/min", "cmt/min", "utts", "speech%", "utt s", "kf/min", "vol dB"]
    print("  ".join(f"{c:>8}" if c != "session" else f"{c:<22}" for c in cols))
    all_flags = []
    for d in sessions:
        row, flags = audit_session(d)
        print("  ".join(f"{row.get(c, '-')!s:>8}" if c != "session" else f"{row[c]:<22}" for c in cols))
        all_flags += [f"{row['session']}: {f}" for f in flags]
    print("\nflags:" if all_flags else "\nno flags")
    for f in all_flags:
        print("  " + f)


if __name__ == "__main__":
    main()
