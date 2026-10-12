"""Feasibility check for T1: transcribe real livestream utterances with sherpa-onnx Zipformer models
and measure speed (real-time factor) on this CPU.

Utterances come from the VAD segments of recorded sessions (utterances.jsonl + audio16k_*.flac);
a contiguous stretch is taken from the middle of each session, away from the opening greetings.
Transcripts are collected data, so they go to data/asr_probe/ (not committed); the summary is printed.

    uv run python scripts/asr_probe.py /mnt/d/liveclaim/sessions/CH40_... [...] \
        --minutes 3 --models models/asr/sherpa-onnx-zipformer-vi-30M-int8-2026-02-09 \
        --methods greedy_search modified_beam_search --threads 1 4
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf


def model_files(model_dir: Path) -> dict[str, str]:
    def pick(prefix: str) -> str:
        files = sorted(model_dir.glob(f"{prefix}*.int8.onnx")) or sorted(model_dir.glob(f"{prefix}*.onnx"))
        return str(files[0])
    return {"encoder": pick("encoder"), "decoder": pick("decoder"), "joiner": pick("joiner"),
            "tokens": str(model_dir / "tokens.txt")}


def load_utterances(session: Path, minutes: float, offset_frac: float = 0.4) -> list[dict]:
    """A contiguous run of utterances worth `minutes` of speech, starting at offset_frac of the session."""
    utts = [json.loads(line) for line in (session / "utterances.jsonl").open(encoding="utf-8")]
    start = int(len(utts) * offset_frac)
    picked, total = [], 0.0
    for u in utts[start:]:
        if total >= minutes * 60:
            break
        part = session / f"audio16k_{u['part']:02d}.flac"
        audio, sr = sf.read(str(part), start=int(u["start_ms"] * 16), stop=int(u["end_ms"] * 16), dtype="float32")
        assert sr == 16000
        picked.append({**u, "samples": audio})
        total += len(audio) / 16000
    return picked


def run(model_dir: Path, method: str, threads: int, utts: list[dict], batch: int,
        hotwords: Path | None = None, hotwords_score: float = 1.5) -> tuple[list[str], float]:
    files = model_files(model_dir)
    extra = {}
    if hotwords:  # needs modified_beam_search and the BPE vocabulary exported next to bpe.model
        extra = {"hotwords_file": str(hotwords), "hotwords_score": hotwords_score,
                 "modeling_unit": "bpe", "bpe_vocab": str(model_dir / "bpe.vocab")}
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        **files, num_threads=threads, sample_rate=16000, feature_dim=80, decoding_method=method,
        max_active_paths=4, **extra)
    texts: list[str] = []
    t0 = time.perf_counter()
    for i in range(0, len(utts), batch):
        streams = []
        for u in utts[i:i + batch]:
            s = recognizer.create_stream()
            s.accept_waveform(16000, u["samples"])
            streams.append(s)
        recognizer.decode_streams(streams)
        texts += [s.result.text for s in streams]
    return texts, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--minutes", type=float, default=3.0, help="speech per session")
    ap.add_argument("--models", nargs="+", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", default=["greedy_search"])
    ap.add_argument("--threads", nargs="+", type=int, default=[1])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--hotwords", type=Path, help="one phrase per line, upper case")
    ap.add_argument("--hotwords-scores", nargs="+", type=float, default=[1.5])
    ap.add_argument("--out", type=Path, default=Path("data/asr_probe"))
    args = ap.parse_args()

    utts = [u for s in args.sessions for u in load_utterances(s, args.minutes)]
    audio_s = sum(len(u["samples"]) for u in utts) / 16000
    print(f"{len(utts)} utterances, {audio_s / 60:.1f} min of speech from {len(args.sessions)} sessions")
    args.out.mkdir(parents=True, exist_ok=True)
    scores = args.hotwords_scores if args.hotwords else [0.0]
    configs = [(m, d, t, h) for m in args.models for d in args.methods for t in args.threads for h in scores]
    for model, method, threads, score in configs:
        texts, elapsed = run(model, method, threads, utts, args.batch, args.hotwords, score)
        tag = f"{model.name}__{method}__t{threads}" + (f"__hw{score}" if args.hotwords else "")
        with (args.out / f"{tag}.jsonl").open("w", encoding="utf-8") as f:
            for u, text in zip(utts, texts, strict=True):
                f.write(json.dumps({"utterance_id": u["utterance_id"], "duration_ms": u["duration_ms"],
                                    "text": text}, ensure_ascii=False) + "\n")
        words = sum(len(t.split()) for t in texts)
        print(f"{tag}: RTF {elapsed / audio_s:.3f} ({elapsed:.1f} s for {audio_s:.0f} s), "
              f"{words / (audio_s / 60):.0f} words/min, empty {sum(not t.strip() for t in texts)}")

if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
