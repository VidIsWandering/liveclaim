"""Stage the media of recorded sessions on HDFS for replay (claim-check: Kafka messages only carry
paths). Per session: one 16 kHz FLAC clip per VAD utterance, the keyframes, and the product catalog,
under /liveclaim/raw/<session_id>/ — the paths `liveclaim.replay.timeline` puts in its messages.

The upload runs in a throwaway Hadoop client container on the stack's network, because HDFS
clients must reach the DataNode by its container hostname (docs/04-he-thong.md §10).

    uv run python -m liveclaim.replay.stage /mnt/d/liveclaim/sessions/CH40_... [...]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import soundfile as sf

STAGING = Path("data/replay/staging")
CATALOGS = Path("data/derived/catalog")
NETWORK = "liveclaim_default"
HADOOP_IMAGE = "apache/hadoop:3.4.1"


def cut_clips(session_dir: Path, out: Path) -> int:
    """One FLAC clip per utterance, cut from the session's 16 kHz parts. Returns the clip count."""
    out.mkdir(parents=True, exist_ok=True)
    parts: dict[int, object] = {}
    count = 0
    for line in (session_dir / "utterances.jsonl").open(encoding="utf-8"):
        u = json.loads(line)
        clip = out / f"{u['utterance_id']}.flac"
        if clip.exists():
            count += 1
            continue
        if u["part"] not in parts:
            parts[u["part"]], _ = sf.read(str(session_dir / f"audio16k_{u['part']:02d}.flac"), dtype="int16")
        audio = parts[u["part"]]
        sf.write(str(clip), audio[u["start_ms"] * 16:u["end_ms"] * 16], 16000, format="FLAC", subtype="PCM_16")
        count += 1
    return count


def stage_local(session_dir: Path) -> Path:
    sid = session_dir.name
    dest = STAGING / sid
    clips = cut_clips(session_dir, dest / "audio")
    if (session_dir / "keyframes").is_dir():
        shutil.copytree(session_dir / "keyframes", dest / "keyframes", dirs_exist_ok=True)
    catalog = CATALOGS / f"{sid}.json"
    if catalog.exists():
        shutil.copy2(catalog, dest / "catalog.json")
    print(f"{sid}: {clips} audio clips, {len(list((dest / 'keyframes').glob('*.jpg')))} keyframes staged locally")
    return dest


def upload(dirs: list[Path]) -> None:
    fs = "hdfs dfs -fs hdfs://namenode:8020"
    script = f"{fs} -mkdir -p /liveclaim/raw && " + " && ".join(
        f"{fs} -put -f /staging/{d.name} /liveclaim/raw/" for d in dirs)
    subprocess.run(["docker", "run", "--rm", "--network", NETWORK, "-e", "HADOOP_USER_NAME=root",
                    "-v", f"{STAGING.resolve()}:/staging:ro", HADOOP_IMAGE, "bash", "-c", script], check=True)
    print(f"uploaded {len(dirs)} session(s) to hdfs:///liveclaim/raw/")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--local-only", action="store_true", help="prepare the files without uploading")
    args = ap.parse_args()
    dirs = [stage_local(s) for s in args.sessions]
    if not args.local_only:
        upload(dirs)


if __name__ == "__main__":
    main()
