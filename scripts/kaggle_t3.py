"""Train the T3 speech-product matcher on Kaggle (free GPU), like scripts/kaggle_t5.py (docs/models.md T3, 07/12).

    uv run python scripts/kaggle_t3.py upload     # export train, val and dev windows, private Kaggle dataset
    uv run python scripts/kaggle_t3.py push       # start the kernel kaggle/t3/train.py
    uv run python scripts/kaggle_t3.py status
    uv run python scripts/kaggle_t3.py fetch      # metrics, scores and model -> data/t3/, models/t3/
    uv run python scripts/kaggle_t3.py push --cpu # the same kernel without a GPU (e5-small only), for when the GPU
                                                  # queue stalls; status and fetch take --cpu too

Only windows.jsonl leaves the machine: per reviewed layer B window of the train, val and dev channels, the seller's
utterances (PhoWhisper text), the catalog names, the pinned card and the gold product of each utterance, and the
utterances that carry a claim with its product. No test windows, viewer data, audio or video.
"""

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from kaggle_asr import kaggle, username
from t3_eval import load

INPUT = Path("data/kaggle/t3_input")
KERNEL_DIR = Path("kaggle/t3")
RUN_DIR = Path("data/t3")
MODEL_DIR = Path("models/t3")
DATASET_SLUG = "liveclaim-t3-input"
KERNEL_SLUG = "liveclaim-t3"
CPU_KERNEL_DIR = Path("data/kaggle/t3_cpu_kernel")


def rows() -> list[dict]:
    out = []
    for w in load(dev=True, test=False):
        assert w["fold"] != "test"
        out.append({"id": f"{w['session_id']}_{w['start_ms']}", "channel": w["session_id"].split("_")[0],
                    "fold": w["fold"], "group": w["group"], "codes": w["codes"], "names": w["names"],
                    "variants": w["variants"], "texts": w["texts"], "gold": w["gold"], "pins": w["pins"],
                    "claims": [[u, p] for u, p in w["claims"]]})
    return out


def upload() -> None:
    windows = rows()
    INPUT.mkdir(parents=True, exist_ok=True)
    with (INPUT / "windows.jsonl").open("w", encoding="utf-8") as f:
        for w in windows:
            f.write(json.dumps(w, ensure_ascii=False) + "\n")
    utterances: Counter = Counter()
    for w in windows:
        utterances[w["fold"]] += len(w["texts"])
    print(Counter(w["fold"] for w in windows), "windows;", utterances, "utterances")
    user = username()
    meta = {"title": "LiveClaim T3 input", "id": f"{user}/{DATASET_SLUG}", "licenses": [{"name": "other"}]}
    (INPUT / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    if DATASET_SLUG in kaggle("datasets", "list", "--mine", "-s", DATASET_SLUG, "--csv", capture=True):
        kaggle("datasets", "version", "-p", str(INPUT), "-m", "windows update", "-q")
    else:  # datasets are private unless --public is given
        kaggle("datasets", "create", "-p", str(INPUT), "-q")


def slug(cpu: bool) -> str:
    return KERNEL_SLUG + ("-cpu" if cpu else "")


def push(cpu: bool) -> None:
    user = username()
    folder = CPU_KERNEL_DIR if cpu else KERNEL_DIR
    if cpu:
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(KERNEL_DIR / "train.py", folder / "train.py")
    meta = {"id": f"{user}/{slug(cpu)}", "title": slug(cpu), "code_file": "train.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": not cpu,
            "enable_internet": True, "dataset_sources": [f"{user}/{DATASET_SLUG}"]}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    kaggle("kernels", "push", "-p", str(folder))


def fetch(cpu: bool) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{username()}/{slug(cpu)}", "-p", str(RUN_DIR))
    model = RUN_DIR / "t3" / "model"
    if model.is_dir():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for f in model.iterdir():
            shutil.copy2(f, MODEL_DIR / f.name)
        print(f"model in {MODEL_DIR}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["upload", "push", "status", "fetch"])
    ap.add_argument("--cpu", action="store_true", help="the kernel without a GPU, slug liveclaim-t3-cpu")
    args = ap.parse_args()
    if args.cmd == "upload":
        upload()
    elif args.cmd == "push":
        push(args.cpu)
    elif args.cmd == "status":
        kaggle("kernels", "status", f"{username()}/{slug(args.cpu)}")
    else:
        fetch(args.cpu)


if __name__ == "__main__":
    main()
