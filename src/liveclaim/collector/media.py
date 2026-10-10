"""Small media helpers shared by the recorder, recovery and archiving."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def media_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=False,
    )
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def repair_flv(path: Path) -> None:
    """Remux an FLV whose writer was killed: its header still reports the planned -t duration."""
    tmp = path.with_suffix(".remux.flv")
    done = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(path), "-c", "copy", "-f", "flv",
                           str(tmp)], capture_output=True, check=False)
    if done.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        tmp.replace(path)
    else:
        tmp.unlink(missing_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
