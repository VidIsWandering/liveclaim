"""Train the T2 baseline on Kaggle (free GPU), like scripts/kaggle_asr.py.

    uv run python scripts/kaggle_t2.py upload     # export labels, private Kaggle dataset
    uv run python scripts/kaggle_t2.py push       # start the kernel kaggle/t2/train.py
    uv run python scripts/kaggle_t2.py status
    uv run python scripts/kaggle_t2.py fetch      # metrics and model -> data/t2/, models/t2/

Only claims.jsonl leaves the machine: normalized seller speech, span ranges, aspect and risk. No
audio, comments, viewer data, reasons or rule notes.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from kaggle_asr import kaggle, username

from liveclaim.dataset.claims import export

INPUT = Path("data/kaggle/t2_input")
KERNEL_DIR = Path("kaggle/t2")
RUN_DIR = Path("data/t2")
MODEL_DIR = Path("models/t2")
DATASET_SLUG = "liveclaim-t2-input"
KERNEL_SLUG = "liveclaim-t2"


def upload() -> None:
    print(dict(export(INPUT / "claims.jsonl")))
    user = username()
    meta = {"title": "LiveClaim T2 input", "id": f"{user}/{DATASET_SLUG}", "licenses": [{"name": "other"}]}
    (INPUT / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    if DATASET_SLUG in kaggle("datasets", "list", "--mine", "-s", DATASET_SLUG, "--csv", capture=True):
        kaggle("datasets", "version", "-p", str(INPUT), "-m", "labels update", "-q")
    else:  # datasets are private unless --public is given
        kaggle("datasets", "create", "-p", str(INPUT), "-q")


def push() -> None:
    user = username()
    meta = {"id": f"{user}/{KERNEL_SLUG}", "title": KERNEL_SLUG, "code_file": "train.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
            "enable_internet": True, "dataset_sources": [f"{user}/{DATASET_SLUG}"]}
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    kaggle("kernels", "push", "-p", str(KERNEL_DIR))


def fetch() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{username()}/{KERNEL_SLUG}", "-p", str(RUN_DIR))
    model = RUN_DIR / "t2" / "model"
    if model.is_dir():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for f in model.iterdir():
            shutil.copy2(f, MODEL_DIR / f.name)
        print(f"model in {MODEL_DIR}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["upload", "push", "status", "fetch"])
    cmd = ap.parse_args().cmd
    if cmd == "upload":
        upload()
    elif cmd == "push":
        push()
    elif cmd == "status":
        kaggle("kernels", "status", f"{username()}/{KERNEL_SLUG}")
    else:
        fetch()


if __name__ == "__main__":
    main()
