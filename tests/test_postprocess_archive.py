"""End-to-end check of post-processing and archiving on a tiny synthetic session (needs ffmpeg)."""

import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from liveclaim.collector.archive import ARCHIVED_FILE, archive_session, verify_processed
from liveclaim.collector.postprocess import VAD_MODEL, process_session

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or not VAD_MODEL.exists(), reason="needs ffmpeg and the VAD model"
)


def make_session(root: Path, seconds: int = 12) -> Path:
    session = root / "CH99_20261010T000000Z"
    session.mkdir(parents=True)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=size=720x1280:rate=30:duration={seconds}",
         "-f", "lavfi", "-i", f"sine=frequency=300:duration={seconds}:sample_rate=48000",
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", "-f", "flv",
         str(session / "video_00.flv")],
        check=True,
    )
    events = session / "events.jsonl.gz"
    with gzip.open(events, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"recv_ms": 1, "method": "WebcastChatMessage", "size": 1, "data": {}}) + "\n")
    manifest = {
        "session_id": session.name, "channel_code": "CH99", "group": "koc", "started_ms": 1_000_000,
        "duration_s": seconds,
        "video_parts": [{"file": "video_00.flv", "started_ms": 1_000_000, "duration_s": float(seconds)}],
        "events": {"sha256": hashlib.sha256(events.read_bytes()).hexdigest()},
    }
    (session / "manifest.json").write_text(json.dumps(manifest))
    return session


def test_process_verify_and_archive(tmp_path):
    session = make_session(tmp_path / "staging")
    assert verify_processed(session) == ["not post-processed"]

    result = process_session(session, threads=2)
    assert result["keyframes"] in (2, 3)  # one frame every 5 s over 12 s
    assert verify_processed(session) == []

    record = archive_session(session, tmp_path / "archive", delete_raw=False)
    archived = tmp_path / "archive" / session.name
    assert (archived / "evidence_00.mp4").exists() and not (archived / "video_00.flv").exists()
    assert (session / "video_00.flv").exists() and (session / ARCHIVED_FILE).exists()
    assert record["raw_deleted"] is False

    archive_session(session, tmp_path / "archive2", delete_raw=True)
    assert not session.exists()
