"""T2 on the transcript the pipeline actually sees: Zipformer (the ASR service's configuration) against PhoWhisper,
on the reviewed dev and test windows (report §4 T2, ablation on the transcript source).

    uv run python scripts/t2_asr_ablation.py decode    # Zipformer text per utterance, cached in data/derived/t2_asr/
    uv run python scripts/t2_asr_ablation.py score

Gold spans are marked on PhoWhisper's text, so spans cannot be matched across transcripts. The comparison is per
utterance, which is what an alert needs: does the utterance hold a claim, and at what highest level (KHONG_RUI_RO <
CAN_CAN_CU < VI_PHAM). Each utterance is cut from the window's audio by its VAD times and decoded as the service
does: Zipformer 70k h, modified beam search, hotwords from the session's catalog at score 3.0. T2 gets the same
context as in t2_eval (the previous utterances, here in the same transcript).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from t2_eval import MODEL, RISKS

from liveclaim.dataset.claims import CONTEXT, load_eval, window_examples
from liveclaim.services.asr import load_recognizer
from liveclaim.services.hotwords import catalog_hotwords
from liveclaim.t2 import ClaimExtractor
from liveclaim.text import normalize

ASR_MODEL = Path("models/asr/sherpa-onnx-zipformer-vi-int8-2025-04-20")
CATALOGS = Path("data/derived/catalog")
OUT = Path("data/derived/t2_asr")
HOTWORDS_SCORE = 3.0
THREADS = 4
BATCH = 16  # as scripts/t1_eval.py
LEVELS = ["NONE", *RISKS]


def window_audio(window: dict) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(Path("data") / window["audio"]), "-ac", "1", "-ar", "16000",
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def decode() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    recognizer = load_recognizer(ASR_MODEL, THREADS, HOTWORDS_SCORE)
    for fold in ("dev", "test"):
        path = OUT / f"{fold}_zipformer.jsonl"
        done = {json.loads(line)["utterance_id"] for line in path.read_text(encoding="utf-8").splitlines()} \
            if path.exists() else set()
        pairs, unreviewed = load_eval(fold)
        if unreviewed:
            sys.exit(f"{fold}: {', '.join(unreviewed)} not reviewed")
        for window, _ in pairs:
            utts = [u for u in window["utterances"] if u["utterance_id"] not in done]
            if not utts:
                continue
            audio = window_audio(window)
            catalog = json.loads((CATALOGS / f"{window['session_id']}.json").read_text(encoding="utf-8"))
            hotwords = "/".join(catalog_hotwords(catalog))
            for i in range(0, len(utts), BATCH):  # a whole window at once took 19 GB and was killed
                batch, streams = utts[i:i + BATCH], []
                for u in batch:
                    stream = recognizer.create_stream(hotwords) if hotwords else recognizer.create_stream()
                    stream.accept_waveform(16000, audio[int(u["start"] * 16000):int(u["end"] * 16000)])
                    streams.append(stream)
                recognizer.decode_streams(streams)
                with path.open("a", encoding="utf-8") as f:
                    for u, s in zip(batch, streams, strict=True):
                        f.write(json.dumps({"utterance_id": u["utterance_id"], "text": s.result.text},
                                           ensure_ascii=False) + "\n")
            print(f"{fold} {window['window_id']}: {len(utts)} utterances", flush=True)


def top_level(levels: list[str]) -> str:
    return max(levels, key=LEVELS.index, default="NONE")


def prf(pairs: list[tuple[bool, bool]]) -> tuple[float, float, float]:
    tp = sum(g and p for g, p in pairs)
    pred, gold = sum(p for _, p in pairs), sum(g for g, _ in pairs)
    precision, recall = tp / pred if pred else 0.0, tp / gold if gold else 0.0
    return precision, recall, 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def macro_f1(gold: list[str], pred: list[str]) -> float:
    return sum(prf([(g == c, p == c) for g, p in zip(gold, pred, strict=True)])[2] for c in LEVELS) / len(LEVELS)


def score() -> None:
    model = ClaimExtractor(MODEL)
    results = {}
    for fold in ("dev", "test"):
        asr = {}
        for line in (OUT / f"{fold}_zipformer.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            asr[row["utterance_id"]] = normalize(row["text"])[0]
        pairs, _ = load_eval(fold)
        gold, pred = {"phowhisper": [], "zipformer": []}, {"phowhisper": [], "zipformer": []}
        for window, labels in pairs:
            examples, _ = window_examples(window, labels)
            order = [u["utterance_id"] for u in window["utterances"]]
            for ex in examples:
                level = top_level([s[3] for s in ex["spans"]])
                i = order.index(ex["id"])
                asr_words = asr.get(ex["id"], [])
                asr_context = [asr.get(order[j], []) for j in range(max(0, i - CONTEXT), i)]
                for source, words, context in (("phowhisper", ex["words"], ex["context"]),
                                               ("zipformer", asr_words, asr_context)):
                    raw = model.outputs([(" ".join(words), [" ".join(c) for c in context])])[0] if words else None
                    claims = model._claims(*raw) if raw else []
                    gold[source].append(level)
                    pred[source].append(top_level([c.risk for c in claims]))
        results[fold] = {}
        print(f"{fold}: {len(gold['phowhisper'])} utterances")
        for source in ("phowhisper", "zipformer"):
            g, p = gold[source], pred[source]
            has = prf([(a != "NONE", b != "NONE") for a, b in zip(g, p, strict=True)])
            vp = prf([(a == "VI_PHAM", b == "VI_PHAM") for a, b in zip(g, p, strict=True)])
            flag = prf([(a in ("CAN_CAN_CU", "VI_PHAM"), b in ("CAN_CAN_CU", "VI_PHAM")) for a, b in zip(g, p, strict=True)])
            results[fold][source] = {"has_claim": has, "vi_pham": vp, "needs_evidence_or_worse": flag,
                                     "top_level_macro_f1": macro_f1(g, p)}
            print(f"  {source:10}  has claim P {has[0]:.3f} R {has[1]:.3f} F1 {has[2]:.3f}   "
                  f"CAN_CAN_CU+ F1 {flag[2]:.3f}   VI_PHAM P {vp[0]:.3f} R {vp[1]:.3f} F1 {vp[2]:.3f}   "
                  f"top level macro-F1 {macro_f1(g, p):.3f}")
    (OUT / "score.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["decode", "score"])
    {"decode": decode, "score": score}[ap.parse_args().command]()


if __name__ == "__main__":
    main()
