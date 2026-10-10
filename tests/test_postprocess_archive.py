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


def test_recover_interrupted_session(tmp_path):
    from liveclaim.collector.recovery import recover_interrupted

    session = make_session(tmp_path / "staging", seconds=8)
    (session / "manifest.json").unlink()
    (session / "events.jsonl.gz").unlink()
    (session / "events.jsonl").write_text(
        json.dumps({"recv_ms": 1_000_000 + 7_000, "method": "WebcastChatMessage", "size": 3, "data": {}}) + "\n"
        + '{"recv_ms": 1000009000, "method": "Webcast'  # cut off mid-write
    )
    (session / "recording.json").write_text(json.dumps(
        {"channel_code": "CH99", "group": "seller", "started_ms": 1_000_000, "deadline_ms": 4_600_000}))
    (session / "ffmpeg.log").write_text("--- video_00.flv 1970-01-01T00:16:40.500+00:00\n")

    m = recover_interrupted(session)
    assert m["end_reason"] == "interrupted" and m["group"] == "seller"
    assert m["events"]["count"] == 1 and not (session / "events.jsonl").exists()
    assert m["video_parts"][0]["started_ms"] == 1_000_500
    assert 7 <= m["video_parts"][0]["duration_s"] <= 9
    assert verify_processed(session) == ["not post-processed"]
