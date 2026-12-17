"""T3: which catalog product the seller is on, online, from speech, pinned cards and, where it is unsure, a VLM
reading the keyframe (docs/models.md).

An HMM over the session's products and NONE. Transitions are sticky, since a seller stays on one product
for a while; the emission of each state adds the pinned card and a lexical match of the catalog name.
Forward filtering answers at once, so a claim leaves with its product; fixed-lag smoothing, which sees
a few utterances ahead, is the correction the design sends later under the same claim id.

Plain numpy with a JSON-sized state, so it runs inside applyInPandasWithState.
"""

from __future__ import annotations

import bisect
import itertools
import math
from dataclasses import dataclass

import numpy as np

from liveclaim.text import words_of

NONE = "NONE"
# When Q23 asks the VLM (services/vlm.py): below this top belief the tracker is wrong on 80% of utterances, and
# at most once per this much session time per session, since one call takes about a minute on this CPU.
ASK_BELOW = 0.6
ASK_EVERY_MS = 120_000
# Words on nearly every listing: they say nothing about which product is meant.
GENERIC = frozenset(["kem", "sữa", "rửa", "mặt", "nước", "serum", "dưỡng", "da", "hỗ", "trợ", "giảm", "làm", "cho", "và", "của", "với", "chính", "hãng", "tặng", "free", "ship", "ml", "gr", "g", "gram", "sản", "phẩm", "chăm", "sóc", "mới", "loại", "dành", "sạch", "trắng", "sáng", "mụn", "thâm", "nám", "cấp", "ẩm", "mềm", "mịn", "hộp", "chai", "tuýp", "combo", "set"])


@dataclass(frozen=True)
class Params:
    """Picked on the train channels by scripts/t3_eval.py. Sellers rarely say listing names and ASR breaks
    foreign ones, so the lexical weight came out 0; it stays a parameter for the ablation."""

    stay: float = 0.95  # probability of staying on the same state between utterances
    pin: float = 4.0  # log bonus of the pinned card
    lex: float = 0.0  # weight of the lexical score
    none: float = -1.0  # log bonus of NONE
    # Log bonus of the VLM's answer (services/vlm.py), applied once when it arrives. Where it is asked the belief is
    # nearly flat, so any bonus from 0.5 to 4 tips it the same way on the 60-utterance sample (docs/models.md T3).
    vision: float = 2.0


def catalog_terms(names: list[str]) -> list[dict[tuple[str, ...], float]]:
    """Per product, its distinctive words and word pairs with an inverse-frequency weight."""
    grams: list[set[tuple[str, ...]]] = []
    for name in names:
        words = [w for w in words_of(name) if not w.isdigit()]
        useful = {(w,) for w in words if w not in GENERIC and len(w) > 1}
        useful |= {pair for pair in itertools.pairwise(words) if not (pair[0] in GENERIC and pair[1] in GENERIC)}
        grams.append(useful)
    frequency: dict[tuple[str, ...], int] = {}
    for terms in grams:
        for term in terms:
            frequency[term] = frequency.get(term, 0) + 1
    n = len(names)
    return [{t: math.log(1 + n / frequency[t]) * len(t) for t in terms} for terms in grams]


def lexical_scores(words: list[str], terms: list[dict[tuple[str, ...], float]]) -> np.ndarray:
    """Weight of each product's terms found in the words."""
    seen = {(w,) for w in words} | set(itertools.pairwise(words))
    return np.array([sum(weight for term, weight in t.items() if term in seen) for t in terms])


def emissions(score: np.ndarray, pin_index: int | None, params: Params) -> np.ndarray:
    """Log emission of each product and, last, of NONE."""
    log_e = np.append(params.lex * score, params.none)
    if pin_index is not None:
        log_e[pin_index] += params.pin
    return log_e


def transition(n_states: int, stay: float) -> np.ndarray:
    move = (1 - stay) / max(1, n_states - 1)
    return np.full((n_states, n_states), move) + np.eye(n_states) * (stay - move)


def forward_step(belief: np.ndarray, log_e: np.ndarray, trans: np.ndarray) -> np.ndarray:
    prior = belief @ trans
    post = prior * np.exp(log_e - log_e.max())
    return post / post.sum()


def fixed_lag(log_es: np.ndarray, trans: np.ndarray, lag: int | None) -> np.ndarray:
    """Most likely state at each step given observations up to `lag` steps later (None: the whole run)."""
    steps, n = log_es.shape
    forward = np.zeros((steps, n))
    belief = np.full(n, 1 / n)
    for t in range(steps):
        belief = forward_step(belief, log_es[t], trans)
        forward[t] = belief
    out = np.zeros(steps, dtype=int)
    for t in range(steps):
        last = steps - 1 if lag is None else min(steps - 1, t + lag)
        back = np.ones(n)
        for k in range(last, t, -1):
            back = trans @ (np.exp(log_es[k] - log_es[k].max()) * back)
            back /= back.sum()
        out[t] = int((forward[t] * back).argmax())
    return out


class PinHistory:
    """Card changes of a session as [[session ms, code or None], ...]. A transcript reaches the query seconds
    after the cards shown while it was spoken, so a card is looked up by the time of speech, not of arrival."""

    KEEP = 200

    def __init__(self, changes: list | None = None):
        self.changes = changes or []

    def add(self, t_ms: int, code: str | None) -> None:
        bisect.insort(self.changes, [t_ms, code], key=lambda c: c[0])
        del self.changes[:-self.KEEP]

    def at(self, t_ms: int) -> str | None:
        i = bisect.bisect_right(self.changes, t_ms, key=lambda c: c[0])
        return self.changes[i - 1][1] if i else None


class ProductTracker:
    """Forward filtering for one session; `belief` is its whole state."""

    def __init__(self, codes: list[str], names: list[str], params: Params | None = None,
                 belief: list[float] | None = None):
        self.codes = codes
        self.states = [*codes, NONE]
        self.params = params or Params()
        self.terms = catalog_terms(names)
        self.trans = transition(len(self.states), self.params.stay)
        n = len(self.states)
        self.belief = np.array(belief) if belief is not None else np.full(n, 1 / n)

    def step(self, text: str, pinned: str | None) -> tuple[str, float]:
        """The product of an utterance and its probability."""
        score = lexical_scores(words_of(text), self.terms)
        pin_index = self.codes.index(pinned) if pinned in self.codes else None
        self.belief = forward_step(self.belief, emissions(score, pin_index, self.params), self.trans)
        best = int(self.belief.argmax())
        return self.states[best], float(self.belief[best])

    def observe(self, answer: str) -> None:
        """The VLM's answer, a code or NONE, about an utterance already passed: evidence without a time step, so
        the utterances after it follow it while the stickiness lasts. An answer outside the catalog is ignored."""
        if answer in self.states:
            log_e = np.zeros(len(self.states))
            log_e[self.states.index(answer)] = self.params.vision
            post = self.belief * np.exp(log_e)
            self.belief = post / post.sum()


def ask_vlm(score: float | None, pinned: str | None, has_claim: bool, end_ms: int, last_ms: int | None) -> bool:
    """Whether to ask the VLM about this utterance: only a claim's product is worth a minute of CPU, and a pinned
    card is better evidence than the VLM's reading of the frame."""
    return (has_claim and pinned is None and score is not None and score < ASK_BELOW
            and (last_ms is None or end_ms - last_ms >= ASK_EVERY_MS))


_catalogs: dict[str, tuple[list, list, dict]] = {}


def session_catalog(session_id: str, webhdfs: str) -> tuple[list, list, dict]:
    """Product codes, names, and TikTok product id -> code, once per session per process."""
    import requests

    if session_id not in _catalogs:
        res = requests.get(f"{webhdfs}/{session_id}/catalog.json?op=OPEN&user.name=root", timeout=30)
        products = res.json()["products"] if res.status_code == 200 else []
        _catalogs[session_id] = ([p["code"] for p in products], [p.get("name") or "" for p in products],
                                 {str(p["product_id"]): p["code"] for p in products})
    return _catalogs[session_id]
