"""Run PhoWhisper-large transcription of recorded sessions on Kaggle (free GPU).

    uv run python scripts/kaggle_asr.py export      # stage audio16k + utterances of untranscribed sessions
    uv run python scripts/kaggle_asr.py upload      # private Kaggle dataset (create, then new versions)
    uv run python scripts/kaggle_asr.py push        # start the kernel kaggle/phowhisper/transcribe.py
    uv run python scripts/kaggle_asr.py status
    uv run python scripts/kaggle_asr.py fetch       # transcripts -> data/transcripts/phowhisper/

Only the 16 kHz audio and the VAD segment list leave the machine (no comments, video or viewer
data), into a private dataset. The Kaggle API token (Settings > API > API Tokens) is read from
KAGGLE_API_TOKEN in .env, like every other secret of the project.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

ARCHIVE = Path("/mnt/d/liveclaim/sessions")
EXPORT_DIR = Path("data/kaggle/asr_input")
KERNEL_DIR = Path("kaggle/phowhisper")
OUT_DIR = Path("data/transcripts/phowhisper")
DATASET_SLUG = "liveclaim-asr-input"
KERNEL_SLUG = "liveclaim-phowhisper"


def kaggle(*args: str, capture: bool = False) -> str:
    load_dotenv(".env")  # KAGGLE_API_TOKEN, inherited by the CLI process
    cmd = ["uvx", "--with", "six", "--from", "kaggle>=2", "kaggle", *args]  # the CLI imports six undeclared
    res = subprocess.run(cmd, check=True, text=True, capture_output=capture)
    return res.stdout if capture else ""


def username() -> str:
    for line in kaggle("config", "view", capture=True).splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    sys.exit("no Kaggle credentials: add KAGGLE_API_TOKEN to .env")


def export(sessions: list[str]) -> None:
    """Stage the given sessions, else every archived session without a transcript yet. Other sessions
    are removed from the staging copy, so a new dataset version only carries what is left to do."""
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    if sessions:
        dirs = [ARCHIVE / s for s in sessions]
    else:
        dirs = sorted(p.parent for p in ARCHIVE.glob("*/utterances.jsonl")
                      if not (OUT_DIR / f"{p.parent.name}.jsonl").exists())
    for old in EXPORT_DIR.iterdir():
        if old.is_dir() and old.name not in {d.name for d in dirs}:
            shutil.rmtree(old)  # a copy; the archive keeps the original
    total = 0
    for d in dirs:
        dest = EXPORT_DIR / d.name
        dest.mkdir(exist_ok=True)
        for f in [d / "utterances.jsonl", *sorted(d.glob("audio16k_*.flac"))]:
            if not (dest / f.name).exists() or (dest / f.name).stat().st_size != f.stat().st_size:
                shutil.copy2(f, dest / f.name)
            total += f.stat().st_size
    print(f"{len(dirs)} sessions, {total / 1e9:.2f} GB in {EXPORT_DIR}")


def upload() -> None:
    user = username()
    meta = {"title": "LiveClaim ASR input", "id": f"{user}/{DATASET_SLUG}", "licenses": [{"name": "other"}]}
    (EXPORT_DIR / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    exists = DATASET_SLUG in kaggle("datasets", "list", "--mine", "-s", DATASET_SLUG, "--csv", capture=True)
    if exists:
        kaggle("datasets", "version", "-p", str(EXPORT_DIR), "-m", "add sessions", "--dir-mode", "zip", "-q")
    else:  # datasets are private unless --public is given
        kaggle("datasets", "create", "-p", str(EXPORT_DIR), "--dir-mode", "zip", "-q")


def push() -> None:
    user = username()
    meta = {"id": f"{user}/{KERNEL_SLUG}", "title": KERNEL_SLUG, "code_file": "transcribe.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
            "enable_internet": True, "dataset_sources": [f"{user}/{DATASET_SLUG}"]}
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    kaggle("kernels", "push", "-p", str(KERNEL_DIR))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("sessions", nargs="*", help="session ids (default: every archived session)")
    for name in ("upload", "push", "status", "fetch"):
        sub.add_parser(name)
    args = ap.parse_args()
    if args.cmd == "export":
        export(args.sessions)
    elif args.cmd == "upload":
        upload()
    elif args.cmd == "push":
        push()
    elif args.cmd == "status":
        kaggle("kernels", "status", f"{username()}/{KERNEL_SLUG}")
    else:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", f"{username()}/{KERNEL_SLUG}", "-p", str(OUT_DIR))
        nested = OUT_DIR / "transcripts"  # the CLI keeps the kernel's output folder (seen on 15/10)
        if nested.is_dir():
            for f in nested.glob("*.jsonl"):
                f.replace(OUT_DIR / f.name)
            if not any(nested.iterdir()):
                nested.rmdir()


if __name__ == "__main__":
    main()
