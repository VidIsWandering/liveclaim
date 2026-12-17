"""The precedent store in Qdrant (docs/models.md, T4): reviewed claims that later claims are compared against.

A point is keyed by its text, so writing the same claim again replaces it: a moderator's decision overrides what
the LLM said about that claim. Sources are `label` (the reviewed dataset), `llm` and `moderator`.
"""

from __future__ import annotations

import uuid

import numpy as np
import requests

from liveclaim.embed import DIMENSIONS
from liveclaim.t4 import Precedent

COLLECTION = "precedents"
NAMESPACE = uuid.UUID("5f0c3b52-7a59-4a0e-9a4b-2b1c6f0a7d11")


def point_id(text: str) -> str:
    return str(uuid.uuid5(NAMESPACE, text))


class PrecedentStore:
    def __init__(self, url: str, http=requests):
        self.url = f"{url}/collections/{COLLECTION}"
        self.http = http

    def ensure(self) -> None:
        if self.http.get(self.url, timeout=10).status_code == 200:
            return
        res = self.http.put(self.url, json={"vectors": {"size": DIMENSIONS, "distance": "Cosine"}}, timeout=30)
        res.raise_for_status()

    def upsert(self, rows: list[tuple[np.ndarray, dict]]) -> None:
        """(vector, payload with text, risk, rules, aspect, source, why) rows."""
        points = [{"id": point_id(p["text"]), "vector": [float(x) for x in v], "payload": p} for v, p in rows]
        self.http.put(f"{self.url}/points?wait=true", json={"points": points}, timeout=60).raise_for_status()

    def search(self, vector: np.ndarray, k: int = 7) -> list[Precedent]:
        body = {"vector": [float(x) for x in vector], "limit": k, "with_payload": True}
        res = self.http.post(f"{self.url}/points/search", json=body, timeout=30)
        res.raise_for_status()
        return [Precedent(h["payload"]["text"], h["payload"]["risk"], tuple(h["payload"].get("rules", [])), h["score"],
                          h["payload"].get("source", "label"), h["payload"].get("why", "")) for h in res.json()["result"]]
