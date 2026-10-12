"""Kaggle kernel: transcribe every VAD utterance of the uploaded sessions with PhoWhisper-large.

Input dataset (attached to the kernel): <session_id>/audio16k_*.flac + <session_id>/utterances.jsonl.
Output: /kaggle/working/transcripts/<session_id>.jsonl, one line per utterance with the text and
signals for spotting hallucinations (average log-probability, compression ratio). Sessions that
already have an output file are skipped, so a run that hits the time limit can be resumed.

Runs on one GPU in fp16 with greedy decoding; utterances are at most about 15 s, so each fits the
30 s Whisper window without chunking.
"""

import glob
import json
import os
import sys
import time
import zlib

import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

MODEL = "vinai/PhoWhisper-large"
INPUT = "/kaggle/input"  # datasets are mounted at varying depths (/kaggle/input/datasets/<owner>/<slug>)
OUTPUT = "/kaggle/working/transcripts"
BATCH = int(os.environ.get("BATCH", "24"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


def compression_ratio(text: str) -> float:
    data = text.encode("utf-8")
    return len(data) / max(1, len(zlib.compress(data)))


def load_audio(session_dir: str, utts: list[dict]) -> list[np.ndarray]:
    parts: dict[int, np.ndarray] = {}
    out = []
    for u in utts:
        if u["part"] not in parts:
            parts[u["part"]], sr = sf.read(os.path.join(session_dir, f"audio16k_{u['part']:02d}.flac"), dtype="float32")
            assert sr == 16000
        out.append(parts[u["part"]][int(u["start_ms"] * 16):int(u["end_ms"] * 16)])
    return out


def main() -> None:
    os.makedirs(OUTPUT, exist_ok=True)
    print(f"device {DEVICE}, input {INPUT}", flush=True)
    processor = WhisperProcessor.from_pretrained(MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL, torch_dtype=DTYPE).to(DEVICE).eval()
    sessions = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(INPUT, "**", "utterances.jsonl"), recursive=True))
    print(f"{len(sessions)} sessions", flush=True)
    total_audio = total_time = 0.0
    for session_dir in sessions:
        sid = os.path.basename(session_dir)
        out_path = os.path.join(OUTPUT, f"{sid}.jsonl")
        if os.path.exists(out_path):
            continue
        with open(os.path.join(session_dir, "utterances.jsonl"), encoding="utf-8") as f:
            utts = [json.loads(line) for line in f]
        audio = load_audio(session_dir, utts)
        t0 = time.time()
        rows = []
        order = sorted(range(len(utts)), key=lambda i: len(audio[i]))  # similar lengths per batch
        for b in range(0, len(order), BATCH):
            idx = order[b:b + BATCH]
            feats = processor([audio[i] for i in idx], sampling_rate=16000, return_tensors="pt").input_features
            with torch.inference_mode():
                gen = model.generate(feats.to(DEVICE, DTYPE), language="vi", task="transcribe",
                                     max_new_tokens=440, return_dict_in_generate=True, output_scores=True)
            scores = model.compute_transition_scores(gen.sequences, gen.scores, normalize_logits=True)
            texts = processor.batch_decode(gen.sequences, skip_special_tokens=True)
            for j, i in enumerate(idx):
                valid = scores[j][torch.isfinite(scores[j]) & (scores[j] != 0)]
                text = texts[j].strip()
                rows.append((i, {"utterance_id": utts[i]["utterance_id"], "part": utts[i]["part"],
                                 "start_ms": utts[i]["start_ms"], "end_ms": utts[i]["end_ms"], "text": text,
                                 "avg_logprob": round(float(valid.mean()), 4) if len(valid) else None,
                                 "compression_ratio": round(compression_ratio(text), 3)}))
        rows.sort()
        with open(out_path + ".tmp", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for _, r in rows)
        os.replace(out_path + ".tmp", out_path)
        secs = sum(len(a) for a in audio) / 16000
        elapsed = time.time() - t0
        total_audio += secs
        total_time += elapsed
        print(f"{sid}: {len(utts)} utterances, {secs / 60:.1f} min audio in {elapsed:.0f} s "
              f"(x{secs / max(elapsed, 1e-6):.1f} real time)", flush=True)
    print(f"done: {total_audio / 3600:.2f} h audio in {total_time / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
