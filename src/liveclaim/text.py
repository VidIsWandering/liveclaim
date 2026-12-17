"""The text form T2 and T5 models see, shared by training and streaming inference.

Labels come from PhoWhisper transcripts (lower case, punctuation), while the streaming ASR gives upper
case without punctuation. Both are reduced to NFC lower-case words without punctuation, so the model
never learns a cue that is missing at inference time (docs/models.md, T2).
"""

from __future__ import annotations

import re
import unicodedata


def normalize(text: str) -> tuple[list[str], list[int]]:
    """Words of the text, and for each NFC character the index of its word (-1 between words).

    Offsets into `unicodedata.normalize("NFC", text)` map to word indices through the second list.
    """
    words: list[str] = []
    owner: list[int] = []
    current: list[str] = []
    for ch in unicodedata.normalize("NFC", text):
        if ch.isalnum():
            current.append(ch.lower())
            owner.append(len(words))
        else:
            if current:
                words.append("".join(current))
                current = []
            owner.append(-1)
    if current:
        words.append("".join(current))
    return words, owner


def words_of(text: str) -> list[str]:
    return normalize(text)[0]


def word_span(owner: list[int], start: int, end: int) -> tuple[int, int] | None:
    """The half-open word range covering characters [start, end), or None if it holds no word."""
    inside = [w for w in owner[start:end] if w >= 0]
    return (inside[0], inside[-1] + 1) if inside else None


def product_text(name: str) -> str:
    """A catalog name without the bracketed promotions sellers put in it ("[MUA 1 TẶNG 1]", "(TẶNG GÓI Ủ)")."""
    text = re.sub(r"[\[(【][^\])】]*[\])】]", " ", name)
    return re.sub(r"\s+", " ", text).strip().lower() or name.lower()
