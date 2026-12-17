"""Retrieval for T4 against gold articles (docs/evaluation.md): Recall@5, MRR@10.

A span's gold articles come from its reviewed rules through RULE_CHUNKS, so no extra labeling is needed;
the task is a proxy for the 300 hand-checked pairs of docs/models.md. Queries are the claims of the channels
held out of training; precedents are the reviewed claims of the other train channels, so a query never finds
itself. Two routes: claim to law text, and claim to similar precedents, whose rules give the articles.

    uv run python scripts/t4_retrieval.py [--dense MODEL ...]     (dense needs sentence-transformers)
"""

import argparse
import collections
import json
import math
import time

from liveclaim.dataset.claims import SPLIT, load_windows, val_channels
from liveclaim.legal import RULE_CHUNKS, load_chunks
from liveclaim.rules.engine import match
from liveclaim.text import words_of

K = 10


def labeled_claims() -> tuple[list, list]:
    """(claim text, aspect, gold article prefixes) with a rule: held-out queries, and precedents."""
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    pairs = load_windows()
    held_out = val_channels(split, {w["session_id"].split("_")[0] for w, _ in pairs})
    query: dict[str, tuple] = {}
    precedent: dict[str, tuple] = {}
    for window, labels in pairs:
        target = query if window["session_id"].split("_")[0] in held_out else precedent
        for span in labels["spans"]:
            gold = {t for r in span.get("rules", []) for t in RULE_CHUNKS.get(r, [])}
            if gold:
                target.setdefault(span["text"], (span["text"], span["aspect"], gold))
    return sorted(query.values(), key=lambda r: r[0]), sorted(precedent.values(), key=lambda r: r[0])


def by_precedent(order: list[int], precedents: list) -> list[str]:
    """Articles of the nearest precedents, nearest first."""
    out: list[str] = []
    for i in order:
        out += [g for g in sorted(precedents[i][2]) if g not in out]
    return out


class Bm25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [collections.Counter(words_of(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.lengths)
        df = collections.Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def rank(self, query: str) -> list[int]:
        terms = set(words_of(query))
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for w in terms & d.keys():
                tf = d[w]
                s += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg))
            scores.append(s)
        return sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:50]


def hit(chunk_id: str, gold: set[str]) -> str | None:
    return next((g for g in gold if chunk_id == g or chunk_id.startswith(g + ":")), None)


def evaluate(name: str, ranked: list[list[str]], rows: list) -> None:
    any5 = cover5 = rr = 0.0
    for ids, (_, _, gold) in zip(ranked, rows, strict=True):
        top5 = {hit(i, gold) for i in ids[:5]} - {None}
        any5 += bool(top5)
        cover5 += len(top5) / len(gold)
        rr += next((1 / (r + 1) for r, i in enumerate(ids[:K]) if hit(i, gold)), 0)
    n = len(rows)
    print(f"{name:44} any@5 {any5 / n:.3f}  Recall@5 {cover5 / n:.3f}  MRR@10 {rr / n:.3f}", flush=True)


def with_rules(ranked: list[str], query: str) -> list[str]:
    """Chunks of the rules the claim text matches come first, in order, then the ranking."""
    first: list[str] = []
    for hit_ in match(query):
        first += [t for t in RULE_CHUNKS.get(hit_.rule, []) if t not in first]
    return first + [i for i in ranked if i not in first]


def fuse(a: list[str], b: list[str], k: int = 60) -> list[str]:
    score: dict[str, float] = collections.defaultdict(float)
    for ranking in (a, b):
        for r, i in enumerate(ranking):
            score[i] += 1 / (k + r + 1)
    return sorted(score, key=score.get, reverse=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dense", nargs="*", default=[])
    ap.add_argument("--penalties", action="store_true", help="index the two penalty decrees too")
    args = ap.parse_args()
    chunks = load_chunks(penalties=args.penalties)
    ids = [c.id for c in chunks]
    texts = [f"{c.title}. {c.text}" for c in chunks]
    rows, precedents = labeled_claims()
    print(len(chunks), "chunks,", len(rows), "held-out claims,", len(precedents), "precedents")
    bm25 = Bm25(texts)
    lexical = [[ids[i] for i in bm25.rank(q)] for q, _, _ in rows]
    evaluate("BM25 on law text", lexical, rows)
    evaluate("BM25 on law text + rule chunks first", [with_rules(r, q[0]) for r, q in zip(lexical, rows, strict=True)], rows)
    prec_bm25 = Bm25([p[0] for p in precedents])
    evaluate("BM25 on precedents", [by_precedent(prec_bm25.rank(q), precedents) for q, _, _ in rows], rows)
    for model_name in args.dense:
        import numpy as np
        from sentence_transformers import SentenceTransformer

        started = time.time()
        model = SentenceTransformer(model_name, device="cpu")
        e5 = "e5" in model_name
        doc = model.encode([("passage: " if e5 else "") + t for t in texts], batch_size=32, normalize_embeddings=True,
                           show_progress_bar=False)
        indexed = time.time() - started
        started = time.time()
        qry = model.encode([("query: " if e5 else "") + q for q, _, _ in rows], batch_size=32, normalize_embeddings=True,
                           show_progress_bar=False)
        per_query = (time.time() - started) / len(rows)
        dense = [[ids[i] for i in np.argsort(-(doc @ v))[:50]] for v in qry]
        short = model_name.split("/")[-1]
        print(f"{short}: index {indexed:.0f} s, {per_query * 1000:.0f} ms per query", flush=True)
        evaluate(f"dense {short}", dense, rows)
        hybrid = [fuse(a, b) for a, b in zip(lexical, dense, strict=True)]
        evaluate(f"hybrid BM25 + {short}", hybrid, rows)
        evaluate(f"hybrid + rule chunks first ({short})", [with_rules(r, q[0]) for r, q in zip(hybrid, rows, strict=True)], rows)
        past = model.encode([("passage: " if e5 else "") + p[0] for p in precedents], batch_size=32,
                            normalize_embeddings=True, show_progress_bar=False)
        near = [by_precedent(list(np.argsort(-(past @ v))[:40]), precedents) for v in qry]
        evaluate(f"precedents, dense {short}", near, rows)
        evaluate(f"precedents + rule chunks first ({short})", [with_rules(r, q[0]) for r, q in zip(near, rows, strict=True)], rows)


if __name__ == "__main__":
    main()
