"""SigLIP2 image and text embeddings on CPU (ONNX), for the image signal of T3 (docs/03-ai.md).

The catalog holds product names but no product photos (TikTok's live-shopping events carry none), so a keyframe
can be compared with the names (zero-shot), or with frames seen earlier while that product's card was pinned.

    models/siglip2/  <- onnx-community/siglip2-base-patch16-224-ONNX: onnx/vision_model.onnx, onnx/text_model.onnx,
                        tokenizer.json
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

SIZE = 224
MAX_TOKENS = 64  # SigLIP's text tower was trained on 64 tokens, padded to that length and lower-cased


def pixels(image) -> np.ndarray:
    """One PIL image as the model's input: RGB, 224 x 224 bilinear, scaled to [-1, 1], channels first."""
    from PIL import Image

    rgb = np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    return ((rgb - 0.5) / 0.5).transpose(2, 0, 1)


def product_text(name: str) -> str:
    """A catalog name without the bracketed promotions sellers put in it ("[MUA 1 TẶNG 1]", "(TẶNG GÓI Ủ)")."""
    text = re.sub(r"[\[(【][^\])】]*[\])】]", " ", name)
    return re.sub(r"\s+", " ", text).strip().lower() or name.lower()


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Siglip:
    def __init__(self, model_dir: Path | str, threads: int = 1, text: bool = True):
        model_dir = Path(model_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self.vision = ort.InferenceSession(str(model_dir / "onnx/vision_model.onnx"), options, providers=providers)
        self.text = (ort.InferenceSession(str(model_dir / "onnx/text_model.onnx"), options, providers=providers)
                     if text else None)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding(length=MAX_TOKENS, pad_id=0, pad_token="<pad>")

    def images(self, images: list) -> np.ndarray:
        """Unit embeddings of PIL images, one per call: like T2, batch composition must not change a result."""
        return np.stack([unit(self.vision.run(["pooler_output"], {"pixel_values": pixels(im)[None]})[0][0])
                         for im in images])

    def texts(self, texts: list[str]) -> np.ndarray:
        ids = np.array([e.ids for e in self.tokenizer.encode_batch([t.lower() for t in texts])], dtype=np.int64)
        return unit(self.text.run(["pooler_output"], {"input_ids": ids})[0])
