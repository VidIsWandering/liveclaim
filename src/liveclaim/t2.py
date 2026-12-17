"""T2 inference: claim spans, aspect and risk from a transcript, on ONNX int8 (docs/models.md).

Pure CPU with onnxruntime and tokenizers, no torch, so it runs inside a Spark Python worker (Embedded)
and behind an HTTP service (Served) unchanged: the Embedded vs Served comparison uses this one class.
Must stay in step with `encode`, `decode`, `merge_spans` and `word_outputs` of kaggle/t2/train.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from liveclaim.text import words_of

PAD_ID = 1


@dataclass(frozen=True)
class Claim:
    start: int  # word range in the normalized utterance, end excluded
    end: int
    text: str
    aspect: str
    risk: str
    risk_score: float


def decode_tags(tags: list[str]) -> list[tuple[int, int, str]]:
    """Spans (start, end, aspect) from word tags; an I- tag that continues nothing opens a span."""
    spans: list[tuple[int, int, str]] = []
    start = aspect = None
    for i, tag in enumerate([*tags, "O"]):
        kind, current = (tag[0], tag[2:]) if tag != "O" else ("O", None)
        if start is not None and (kind != "I" or current != aspect):
            spans.append((start, i, aspect))
            start = None
        if kind != "O" and start is None:
            start, aspect = i, current
    return spans


def merge_spans(spans: list[tuple[int, int, str]], gap: int, min_words: int) -> list[tuple[int, int, str]]:
    """Join same-aspect neighbours at most `gap` words apart, then drop shorter leftovers."""
    out: list[list] = []
    for start, end, aspect in sorted(spans):
        if out and out[-1][2] == aspect and start - out[-1][1] <= gap:
            out[-1][1] = end
        else:
            out.append([start, end, aspect])
    return [(a, b, aspect) for a, b, aspect in out if b - a >= min_words]


class ClaimExtractor:
    def __init__(self, model_dir: Path | str, threads: int = 1):
        model_dir = Path(model_dir)
        config = json.loads((model_dir / "t2.json").read_text(encoding="utf-8"))
        self.tags: list[str] = config["tags"]
        self.risks: list[str] = config["risks"]
        self.context: int = config["context"]
        self.max_context_words: int = config["max_context_words"]
        self.merge_gap: int = config.get("merge_gap", -1)  # -1: touching spans stay apart
        self.min_words: int = config.get("min_words", 1)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(config["max_len"], strategy="only_first")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_dir / "model.int8.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def encode(self, words: list[str], context: list[list[str]]) -> tuple[list[int], list[int]]:
        """Token ids, and the first-subword position of each target word (-1 if truncated away)."""
        ctx = [w for utt in context[len(context) - self.context:] for w in utt][-self.max_context_words:] \
            if self.context else []
        enc = (self.tokenizer.encode(ctx, words, is_pretokenized=True) if ctx
               else self.tokenizer.encode(words, is_pretokenized=True))
        target = 1 if ctx else 0
        first: dict[int, int] = {}
        for pos, (word, seq) in enumerate(zip(enc.word_ids, enc.sequence_ids, strict=True)):
            if word is not None and seq == target and word not in first:
                first[word] = pos
        return enc.ids, [first.get(i, -1) for i in range(len(words))]

    def extract(self, utterances: list[tuple[str, list[str]]]) -> list[list[Claim]]:
        """Claims of each (text, previous utterance texts), in input order."""
        return [self._claims(*out) if out else [] for out in self.outputs(utterances)]

    def outputs(self, utterances: list[tuple[str, list[str]]]) -> list[tuple | None]:
        """Per utterance (words, first-subword positions, tag logits, risk logits), None for an empty one."""
        words = [words_of(text) for text, _ in utterances]
        encoded = [self.encode(w, [words_of(c) for c in ctx]) if w else ([], [])
                   for w, (_, ctx) in zip(words, utterances, strict=True)]
        keep = [i for i, w in enumerate(words) if w]
        out: list[tuple | None] = [None for _ in utterances]
        if not keep:
            return out
        width = max(len(encoded[i][0]) for i in keep)
        ids = np.full((len(keep), width), PAD_ID, dtype=np.int64)
        mask = np.zeros((len(keep), width), dtype=np.int64)
        for row, i in enumerate(keep):
            n = len(encoded[i][0])
            ids[row, :n] = encoded[i][0]
            mask[row, :n] = 1
        tag_logits, risk_logits = self.session.run(None, {"input_ids": ids, "attention_mask": mask})
        for row, i in enumerate(keep):
            out[i] = (words[i], encoded[i][1], tag_logits[row], risk_logits[row])
        return out

    def span_risk(self, positions: list[int], risk_logits: np.ndarray, start: int, end: int) -> tuple[str, float]:
        """Risk of words [start, end): the head's mean over the span's first subwords, as in training."""
        kept = [p for p in positions[start:end] if p >= 0]
        if not kept:
            return self.risks[0], 0.0
        mean = risk_logits[kept].mean(0)
        probs = np.exp(mean - mean.max())
        probs /= probs.sum()
        best = int(probs.argmax())
        return self.risks[best], round(float(probs[best]), 4)

    def _claims(self, words: list[str], positions: list[int], tag_logits: np.ndarray,
                risk_logits: np.ndarray) -> list[Claim]:
        tags = [self.tags[int(tag_logits[p].argmax())] if p >= 0 else "O" for p in positions]
        claims = []
        for start, end, aspect in merge_spans(decode_tags(tags), self.merge_gap, self.min_words):
            risk, score = self.span_risk(positions, risk_logits, start, end)
            claims.append(Claim(start, end, " ".join(words[start:end]), aspect, risk, score))
        return claims


_shared: dict[str, ClaimExtractor] = {}


def shared_extractor(model_dir: str) -> ClaimExtractor:
    """One model per process. The cache must live in an imported module: a function that Spark ships by value
    arrives with fresh globals in every task, so a global of the application file reloads the model each time."""
    if model_dir not in _shared:
        _shared[model_dir] = ClaimExtractor(model_dir)
    return _shared[model_dir]
