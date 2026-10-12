"""Word and character error rates of ASR outputs against a reference transcript.

Until layer D (hand-corrected transcripts) exists, the reference is PhoWhisper-large, so the numbers
measure distance to PhoWhisper, not true accuracy. Text is normalized before comparison (NFC, lower
case, punctuation removed). Reference utterances that look like Whisper hallucinations (repetitive
output: compression ratio above 2.4, or average log-probability below -1.0) are skipped, as are
utterances containing digits, which PhoWhisper writes as numbers and Zipformer as words.

    uv run python scripts/asr_wer.py --ref data/transcripts/phowhisper data/asr_probe/*.jsonl
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower()
    return PUNCT.sub(" ", text).split()


def edit_distance(ref: list, hyp: list) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def load_reference(ref_dir: Path) -> dict[str, str]:
    refs = {}
    for path in ref_dir.glob("*.jsonl"):
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            hallucinated = (r.get("compression_ratio") or 0) > 2.4 or (r.get("avg_logprob") or 0) < -1.0
            if r["text"].strip() and not hallucinated and not re.search(r"\d", r["text"]):
                refs[r["utterance_id"]] = r["text"]
    return refs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("hyps", nargs="+", type=Path, help="JSONL files with utterance_id and text")
    ap.add_argument("--ref", type=Path, required=True, help="directory of reference JSONL files")
    args = ap.parse_args()
    refs = load_reference(args.ref)
    print(f"{len(refs)} usable reference utterances")
    for hyp_path in args.hyps:
        words = chars = w_err = c_err = n = 0
        for line in hyp_path.open(encoding="utf-8"):
            h = json.loads(line)
            ref = refs.get(h["utterance_id"])
            if ref is None:
                continue
            r_words, h_words = normalize(ref), normalize(h["text"])
            words += len(r_words)
            w_err += edit_distance(r_words, h_words)
            r_chars, h_chars = list("".join(r_words)), list("".join(h_words))
            chars += len(r_chars)
            c_err += edit_distance(r_chars, h_chars)
            n += 1
        if n:
            print(f"{hyp_path.stem}: {n} utterances, WER {w_err / words:.3f}, CER {c_err / chars:.3f}")


if __name__ == "__main__":
    main()
