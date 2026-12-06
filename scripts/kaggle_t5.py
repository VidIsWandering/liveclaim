"""Train the T5 intent classifier on Kaggle (free GPU), like scripts/kaggle_t2.py.

    uv run python scripts/kaggle_t5.py upload     # export train and dev comments, private Kaggle dataset
    uv run python scripts/kaggle_t5.py push       # start the kernel kaggle/t5/train.py
    uv run python scripts/kaggle_t5.py status
    uv run python scripts/kaggle_t5.py fetch      # metrics and model -> data/t5/, models/t5/

Only comments.jsonl leaves the machine: comment text with @mentions masked, the seller's last two utterances, the
reference intent and its source. No viewer ids, products, test comments, audio or video.
"""

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import layer_c
from kaggle_asr import kaggle, username

INPUT = Path("data/kaggle/t5_input")
KERNEL_DIR = Path("kaggle/t5")
RUN_DIR = Path("data/t5")
MODEL_DIR = Path("models/t5")
DATASET_SLUG = "liveclaim-t5-input"
KERNEL_SLUG = "liveclaim-t5"


def upload() -> None:
    rows = layer_c.training_rows()
    INPUT.mkdir(parents=True, exist_ok=True)
    with (INPUT / "comments.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(Counter((r["split"], r["source"]) for r in rows), Counter((r["split"], r["intent"]) for r in rows))
    user = username()
    meta = {"title": "LiveClaim T5 input", "id": f"{user}/{DATASET_SLUG}", "licenses": [{"name": "other"}]}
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
    model = RUN_DIR / "t5" / "model"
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
