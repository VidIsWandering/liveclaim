"""Finalize sessions whose recorder died (machine turned off, crash) from what is on disk.

The recorder writes the manifest only at the end. If the process is killed, the session folder
keeps ``events.jsonl`` (one line per message, flushed as it goes), the video parts (FLV stays
readable up to the last written tag), ``ffmpeg.log`` with each part's start time, and
``recording.json``. This rebuilds a manifest with ``end_reason: interrupted`` so the session
can be post-processed and archived like any other.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from liveclaim.collector.archive import media_duration
from liveclaim.collector.recorder import MANIFEST_SCHEMA, RECORDING_FILE

_PART_START = re.compile(r"^--- (video_\d{2}\.flv) (\S+)$")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repair_flv(path: Path) -> None:
    """Remux a cut-off FLV so its header reports the real duration (it still says the planned -t)."""
    tmp = path.with_suffix(".remux.flv")
    done = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(path), "-c", "copy", "-f", "flv",
                           str(tmp)], capture_output=True, check=False)
    if done.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        tmp.replace(path)
    else:
        tmp.unlink(missing_ok=True)


def _iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).isoformat(timespec="milliseconds")


def recover_interrupted(session_dir: Path) -> dict[str, Any]:
    if (session_dir / "manifest.json").exists():
        raise ValueError(f"{session_dir.name} already has a manifest")
    info: dict[str, Any] = {}
    if (session_dir / RECORDING_FILE).exists():
        info = json.loads((session_dir / RECORDING_FILE).read_text(encoding="utf-8"))
    code, stamp = session_dir.name.split("_", 1)
    started_ms = info.get("started_ms") or int(
        datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC).timestamp() * 1000)

    raw, gz = session_dir / "events.jsonl", session_dir / "events.jsonl.gz"
    if raw.exists():
        with raw.open("rb") as src, gzip.open(gz, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        raw.unlink()
    by_method: Counter = Counter()
    last_ms = started_ms
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:  # last line cut off mid-write
                    continue
                by_method[rec["method"]] += 1
                last_ms = max(last_ms, rec["recv_ms"])

    part_starts = {}
    if (session_dir / "ffmpeg.log").exists():
        for line in (session_dir / "ffmpeg.log").read_text(encoding="utf-8", errors="replace").splitlines():
            m = _PART_START.match(line.strip())
            if m:
                part_starts[m.group(1)] = int(datetime.fromisoformat(m.group(2)).timestamp() * 1000)
    parts = []
    for path in sorted(session_dir.glob("video_*.flv")):
        repair_flv(path)
        duration = media_duration(path)
        if path.stat().st_size == 0 or duration == 0:
            continue
        start = part_starts.get(path.name, started_ms)
        parts.append({"file": path.name, "started_ms": start, "ended_ms": start + int(duration * 1000),
                      "exit_code": None, "duration_s": round(duration, 2), "size": path.stat().st_size,
                      "sha256": _sha256(path)})
        last_ms = max(last_ms, start + int(duration * 1000))

    room = {}
    if (session_dir / "room.json").exists():
        room = json.loads((session_dir / "room.json").read_text(encoding="utf-8"))
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "session_id": session_dir.name,
        "channel_code": info.get("channel_code", code),
        "group": info.get("group", "unknown"),
        "pilot": info.get("pilot", False),
        "started_at": _iso_ms(started_ms),
        "ended_at": _iso_ms(last_ms),
        "started_ms": started_ms,
        "duration_s": round((last_ms - started_ms) / 1000, 1),
        "end_reason": "interrupted",
        "live_started_at": info.get("live_started_at"),
        "room": room,
        "stream": info.get("stream", {}),
        "video_parts": parts,
        "events": {"file": gz.name, "count": sum(by_method.values()), "by_method": dict(by_method.most_common()),
                   "ws_connects": None, "size": gz.stat().st_size if gz.exists() else 0,
                   "sha256": _sha256(gz) if gz.exists() else None},
        "errors": ["recovered after the recorder stopped unexpectedly"],
        "tool_versions": {},
    }
    (session_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest
