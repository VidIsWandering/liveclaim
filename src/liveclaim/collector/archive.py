"""Archive post-processed sessions to the D: drive; optionally drop the raw 720p video.

A session is archived only when its post-processing outputs check out: every video part has
its audio, 16 kHz audio and evidence video, their durations match the part within a few
seconds, and the keyframe count fits the duration. Everything except the raw ``video_NN.flv``
is copied and size-checked. With ``delete_raw`` (needs the user's go-ahead, see CLAUDE.md),
the staging copy is removed afterwards, raw video included.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from liveclaim.collector.media import media_duration, repair_flv, sha256_file
from liveclaim.collector.postprocess import KEYFRAME_INTERVAL_S, PROCESSED_FILE

ARCHIVED_FILE = "archived.json"
RAW_GLOB = "video_*.flv"
DURATION_TOLERANCE_S = 3.0


def verify_processed(session_dir: Path) -> list[str]:
    """Problems that make a session unsafe to archive (empty list = fine)."""
    if not (session_dir / PROCESSED_FILE).exists():
        return ["not post-processed"]
    manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    problems = []
    total_s = 0.0
    for i, part in enumerate(manifest["video_parts"]):
        expected = part["duration_s"]
        total_s += expected
        for name in (f"audio_{i:02d}.m4a", f"audio16k_{i:02d}.flac", f"evidence_{i:02d}.mp4"):
            path = session_dir / name
            if not path.exists() or path.stat().st_size == 0:
                problems.append(f"missing {name}")
                continue
            got = media_duration(path)
            if abs(got - expected) > DURATION_TOLERANCE_S:
                problems.append(f"{name} lasts {got:.1f}s, video part {expected:.1f}s")
    keyframes = len(list((session_dir / "keyframes").glob("*.jpg")))
    expected_kf = total_s / KEYFRAME_INTERVAL_S
    if abs(keyframes - expected_kf) > 2 * len(manifest["video_parts"]) + 1:
        problems.append(f"{keyframes} keyframes for {total_s:.0f}s of video")
    if not (session_dir / "events.jsonl.gz").exists():
        problems.append("missing events.jsonl.gz")
    return problems


def archive_session(session_dir: Path, archive_root: Path, delete_raw: bool = False) -> dict[str, Any]:
    problems = verify_processed(session_dir)
    if problems:
        raise ValueError(f"{session_dir.name}: " + "; ".join(problems))
    dest = archive_root / session_dir.name
    dest.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in sorted(session_dir.rglob("*")):
        if src.is_dir() or src.match(RAW_GLOB) or src.name == ARCHIVED_FILE:
            continue
        target = dest / src.relative_to(session_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        if target.stat().st_size != src.stat().st_size:
            raise OSError(f"size mismatch after copying {src}")
        copied += src.stat().st_size
    manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["events"]["sha256"] and sha256_file(dest / "events.jsonl.gz") != manifest["events"]["sha256"]:
        raise OSError(f"{session_dir.name}: archived events.jsonl.gz checksum mismatch")
    raw_bytes = sum(p.stat().st_size for p in session_dir.glob(RAW_GLOB))
    record = {
        "archived_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "archive_dir": str(dest),
        "archived_mb": round(copied / 1e6, 1),
        "raw_video_mb": round(raw_bytes / 1e6, 1),
        "raw_deleted": delete_raw,
    }
    (dest / ARCHIVED_FILE).write_text(json.dumps(record, indent=1), encoding="utf-8")
    if delete_raw:
        shutil.rmtree(session_dir)
    else:
        (session_dir / ARCHIVED_FILE).write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def repair_killed_parts(session_dir: Path) -> bool:
    """Remux video parts whose ffmpeg was killed and refresh their manifest entries.

    Recordings made before the recorder repaired such parts itself keep the planned ``-t``
    duration in the FLV header, which fails verification. Returns whether anything changed.
    """
    manifest_path = session_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    changed = False
    for part in manifest["video_parts"]:
        path = session_dir / part["file"]
        if part.get("exit_code") in (0, None) or not path.exists():
            continue
        repair_flv(path)
        duration = round(media_duration(path), 2)
        if abs(duration - part["duration_s"]) > DURATION_TOLERANCE_S:
            part.update(duration_s=duration, size=path.stat().st_size, sha256=sha256_file(path))
            changed = True
    if changed:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return changed
