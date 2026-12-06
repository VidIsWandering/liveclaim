"""T5: viewer signals per product (docs/03-ai.md). Each comment gets an intent and the product it is about.

The intent here is the rule baseline: Vietnamese keyword and teencode patterns, taken in the guideline's priority
NGHI_NGO_PHAN_ANH > Y_DINH_MUA > HOI_THONG_TIN > KHAC (docs/annotation-guideline.md §3). The fine-tuned classifier of
the design replaces `intent_of` once layer C has labels, and is scored against it.

The product is what the seller is on when the comment arrives, from the T3 tracker's history. Measured on the layer C
train and dev comments (08/11, scripts/t5_eval.py, layer B standing in for the tracker, provisional Haiku labels):
0.66 and 0.54, against 0.45 and 0.43 for the pinned card. Looking 5 or 15 seconds back did slightly worse; matching
catalog names in the comment was right on 1 of 6 dev comments (everyday words like "săn", "màu" are in listing names),
like the lexical weight of T3; falling back on the pinned card or giving KHAC comments no product did not help.
Pure Python with a JSON-sized state, so it runs inside applyInPandasWithState.
"""

from __future__ import annotations

import bisect
import re
import unicodedata

from liveclaim.t3 import NONE

HOI, MUA, NGHI, KHAC = "HOI_THONG_TIN", "Y_DINH_MUA", "NGHI_NGO_PHAN_ANH", "KHAC"
INTENTS = (HOI, MUA, NGHI, KHAC)

NO = r"(?:không|khong|ko|k|hk|hông|hong|kh|khom|hum|hem)"
CAN = r"(?:được|đc|dc|đượt)"
QUESTION = re.compile(rf"\?|\b{NO}\s*(?:ạ|a|ak|á|vậy|v|z|em|e|shop|c|chị|cj|anh|b|q\d*)?\s*$|\b(?:hả|à|hông|ko ạ)\b")
REACTION = [  # a reported reaction; asked about before use it is a question (HOI_THONG_TIN)
    r"(?:dùng|xài|sài|bôi|thoa|đắp)\s+(?:xong |vào |thử )?(?:bị|thấy bị)", r"(?:đã|đang|bị)\s+(?:kích ứng|dị ứng)",
    r"(?:nổi|lên)\s+(?:mụn|mẩn|đỏ)\s+(?:quá|nhiều|rồi|luôn)", r"(?:rát|ngứa|châm chích)\s+(?:quá|lắm|rồi|luôn)",
]
PATTERNS = {
    NGHI: [
        r"hàng (?:giả|fake|nhái|dỏm)", r"\bfake\b", r"\blừa\b", r"\bscam\b", r"kém chất lượng",
        rf"{NO}\s+(?:thấy\s+)?(?:hiệu quả|đỡ|cải thiện|ăn thua)", r"chẳng (?:thấy|đỡ)",
        r"giao (?:sai|thiếu|nhầm)", r"sai (?:hàng|màu|mẫu|đơn)", r"thiếu hàng", r"chưa (?:có|nhận|thấy) (?:được )?(?:quà|hàng)",
        r"(?:không|ko|chẳng) giống (?:quảng cáo|hình|mô tả|live)", r"hết hạn", r"(?:date|hạn) (?:gần|cận)",
    ],
    MUA: [
        r"\bchốt\b", r"\bchot\b", r"đã (?:đặt|săn|mua|lấy|chốt|order)", r"\b(?:đặt|order) (?:rồi|r)\b",
        rf"(?:săn|mua|giật) (?:{CAN}|rồi|r)\b", r"^(?:mua|săn|giật|đặt|order|xả)\b", r"\bsăn\b",
        r"(?:em|e|mình|chị|c|tui|tôi) (?:lấy|mua|chốt|đặt|săn|order)\b", r"cho (?:em|e|mình|chị|c) (?:\d|một|hai|ba|xin)",
        r"\b(?:muốn|mún) (?:mua|lấy|thêm)", r"còn hàng", r"còn (?:size|sz|màu|mã|hàng)\b",
        r"(?:bao giờ|lúc nào|khi nào) có hàng", r"\bra (?:đơn|link|mã)\b",
        r"\bhết (?:rồi|r|rùi|rui|mã|hàng|suất|deal)\b", r"(?:k|ko|không|chưa) kịp", r"^(?:thêm|lại|mở thêm|up thêm)\b",
        r"^[0oô] ?đ+$", r"^od$", r"\b0 ?đồng\b", r"^\d{1,3}$",
    ],
    HOI: [
        r"\?", r"\b(?:bao nhiêu|bn|bnhiu|bnhieu|bnh|nhiêu)\b", r"\b(?:nào|gì|j|jv|sao|ntn|mấy)\b", r"thế nào|như nào|ra sao",
        rf"\b{CAN}\s+{NO}\b", r"\bhay\b", r"\b(?:cách|chỉ cách) (?:xài|dùng|sử dụng|sd|thoa|bôi)",
        r"^(?:tư vấn|tv|review|rv|cho (?:em|e|mình) (?:hỏi|xin|xem))\b", r"\b(?:tư vấn|hỏi)\b",
        r"^(?:lên|show|cho xem|xem)\b.*\b(?:đi|với|ạ|nha)\b",
        r"\b(?:da|làn da)\s+(?:em|e|mình|tui|tôi)?\s*(?:dầu|khô|hỗn hợp|hh|nhạy cảm|mụn|mỏng|mõng|yếu|sần|nám|ngăm)",
        r"\b(?:mụn|nám|tàn nhang|thâm|sạm|sưng|đầu đen|lỗ chân lông)\b",
        r"\b(?:ship|giao)\b.*\b(?:mấy|bao lâu|khi nào|lâu)\b", r"\b(?:ib|inbox)\b",
    ],
}
COMPILED = {k: [re.compile(p) for p in v] for k, v in PATTERNS.items()}
COMPILED_REACTION = [re.compile(p) for p in REACTION]


def normal(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().replace("₫", "đ").split())


def intent_of(text: str) -> str:
    """The rule baseline's intent of a comment."""
    t = normal(text)
    asked = bool(QUESTION.search(t))
    if any(p.search(t) for p in COMPILED[NGHI]) or (not asked and any(p.search(t) for p in COMPILED_REACTION)):
        return NGHI
    for intent in (MUA, HOI):
        if any(p.search(t) for p in COMPILED[intent]):
            return intent
    return HOI if asked else KHAC


class ProductHistory:
    """What the T3 tracker said after each utterance, as [[session ms, code], ...]."""

    KEEP = 300

    def __init__(self, changes: list | None = None):
        self.changes = changes or []

    def add(self, t_ms: int, code: str | None) -> None:
        if self.changes and self.changes[-1][1] == code and self.changes[-1][0] <= t_ms:
            return  # only changes are kept
        bisect.insort(self.changes, [t_ms, code], key=lambda c: c[0])
        del self.changes[:-self.KEEP]

    def at(self, t_ms: int) -> str | None:
        i = bisect.bisect_right(self.changes, t_ms, key=lambda c: c[0])
        return self.changes[i - 1][1] if i else None


def product_at(history: ProductHistory, t_ms: int) -> str:
    """The product of a comment made at t_ms."""
    return history.at(t_ms) or NONE


def mask_mentions(text: str) -> str:
    """Replace each @mention by "@user": the word after "@" and up to four more words that start with a capital, since
    TikTok writes display names ("@Lê Bích Ngọc alo" -> "@user alo"). A lone "@" stays."""
    words, out, i = text.split(" "), [], 0
    while i < len(words):
        w = words[i]
        k = w.find("@")
        if k >= 0 and len(w) > k + 1 and w[k + 1] != "@":
            out.append(w[:k] + "@user" + "".join(ch for ch in w[k + 1:] if ch in ",.!?:;)"))
            j = i + 1
            while j < len(words) and j - i <= 4 and words[j][:1].isupper() and words[j][-1:] not in ",.!?:;":
                j += 1
            if j < len(words) and j - i <= 4 and words[j][:1].isupper():  # last name word carries the punctuation
                out[-1] += "".join(ch for ch in words[j] if ch in ",.!?:;")
                j += 1
            i = j
            continue
        out.append(w)
        i += 1
    return " ".join(out)


class IntentClassifier:
    """The fine-tuned intent classifier (kaggle/t5/train.py): ONNX int8 on CPU, with the training kernel's input,
    the comment text and, when the exported run used it, the seller's last two utterances as a second segment.
    Imports onnxruntime and tokenizers lazily, so the rule baseline above stays pure Python.

    With `rules=True` (the deployed method, chosen on dev 07/12/2026 before test was scored) a comment the rules
    call NGHI_NGO_PHAN_ANH keeps that intent: the rules are precise on that rare class (0.80 on dev) where the
    classifier misses most of it. Dev macro-F1, int8, one comment per call: rules 0.579, classifier 0.598, both
    0.675 (fp32: 0.628 and 0.699, at 2.2 times the CPU)."""

    def __init__(self, model_dir: str, threads: int = 1):
        import json
        from pathlib import Path

        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = Path(model_dir)
        config = json.loads((root / "t5.json").read_text(encoding="utf-8"))
        self.intents: list[str] = config["intents"]
        self.context: bool = config["context"]
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(config["max_len"], strategy="only_second" if self.context else "longest_first")
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(root / "model.int8.onnx"), options, providers=["CPUExecutionProvider"])
        self.pad = self.tokenizer.token_to_id("<pad>") or 1

    def classify(self, texts: list[str], said: list[str] | None = None, batch: int = 1,
                 rules: bool = True) -> list[str]:
        """Intent of each comment; `said` is the seller's last two utterances joined by " / " (last 300 chars).
        One comment per model call by default: int8 activations are scaled per batch, so batching would let the
        other comments of a batch change a label, and a replayed comment could get another one (as in T2)."""
        import numpy as np

        out: list[str] = []
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            encs = ([self.tokenizer.encode(t, s or "-") for t, s in zip(chunk, (said or [""] * len(texts))[i:i + batch],
                                                                         strict=True)]
                    if self.context else [self.tokenizer.encode(t) for t in chunk])
            n = max(len(e.ids) for e in encs)
            ids = np.full((len(encs), n), self.pad, dtype=np.int64)
            mask = np.zeros((len(encs), n), dtype=np.int64)
            for k, e in enumerate(encs):
                ids[k, :len(e.ids)] = e.ids
                mask[k, :len(e.ids)] = 1
            logits = self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            out += [self.intents[j] for j in logits.argmax(-1)]
        return [NGHI if rules and intent_of(t) == NGHI else o for t, o in zip(texts, out, strict=True)]


_classifiers: dict[str, IntentClassifier] = {}


def shared_classifier(model_dir: str) -> IntentClassifier:
    """One classifier per process, cached in this imported module (see liveclaim.t2.shared_extractor)."""
    if model_dir not in _classifiers:
        _classifiers[model_dir] = IntentClassifier(model_dir)
    return _classifiers[model_dir]
