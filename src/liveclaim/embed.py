"""Claim embeddings for the precedent store (docs/03-ai.md, T4): multilingual-e5-small on ONNX, CPU, no torch.

Chosen on 07/11/2026 over Vietnamese_Embedding: the same rule accuracy (0.84) at a fifth of the size and a tenth
of the encoding time. One text per call, like T1 and T2 (docs/04-he-thong.md §10). E5 wants a role prefix.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MAX_TOKENS = 128
DIMENSIONS = 384


class Embedder:
    def __init__(self, model_dir: Path | str, threads: int = 2):
        model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(MAX_TOKENS)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_dir / "onnx" / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def _encode(self, text: str) -> np.ndarray:
        enc = self.tokenizer.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self.session.run(None, feed)[0][0]
        vector = hidden.mean(0)
        return vector / np.linalg.norm(vector)

    def query(self, text: str) -> np.ndarray:
        return self._encode(f"query: {text}")

    def passage(self, text: str) -> np.ndarray:
        return self._encode(f"passage: {text}")
