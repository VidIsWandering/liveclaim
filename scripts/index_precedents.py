"""Load the reviewed claims of the train channels into Qdrant as precedents (docs/models.md, T4).

    uv run python scripts/index_precedents.py [--url http://localhost:26333]

Dev and test channels stay out, so an evaluation never finds its own answer. Idempotent: a point is keyed by text.
"""

import argparse
import json

from liveclaim.dataset.claims import SPLIT, load_windows
from liveclaim.embed import Embedder
from liveclaim.precedents import PrecedentStore


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://localhost:26333")
    args = ap.parse_args()
    fold = {c["code"]: c["split"] for c in json.loads(SPLIT.read_text(encoding="utf-8"))["channels"]}
    claims: dict[str, dict] = {}
    for window, labels in load_windows():
        if fold[window["session_id"].split("_")[0]] != "train":
            continue
        for s in labels["spans"]:
            claims[s["text"]] = {"text": s["text"], "risk": s["risk"], "rules": s.get("rules", []), "aspect": s["aspect"],
                                 "source": "label", "why": s.get("why", "")}
    store = PrecedentStore(args.url)
    store.ensure()
    embedder = Embedder("models/embed/multilingual-e5-small", threads=4)
    rows = [(embedder.passage(text), payload) for text, payload in claims.items()]
    for i in range(0, len(rows), 256):
        store.upsert(rows[i:i + 256])
    print(f"{len(rows)} precedents in Qdrant")


if __name__ == "__main__":
    main()
