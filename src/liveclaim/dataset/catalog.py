"""Session product catalogs (layer B, docs/02-du-lieu.md §5.5) built from recorded live-shopping events.

For each session: the products that appeared (cart, pinned card, hot tags) in order of first
appearance, coded P01, P02…, with name, shop, TikTok Shop categories and domain class from the
product cache, how long and when their card was pinned on screen (session milliseconds), and the
keyframe nearest to the middle of the longest pin, for the annotator's picture. Aliases and brands
are left to the annotator. The pinned intervals also seed the product segments.

    uv run python -m liveclaim.dataset.catalog /mnt/d/liveclaim/sessions [--out data/derived/catalog]
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import gzip
import json
import re
from pathlib import Path

from liveclaim.collector.products import ProductCatalog, product_mentions
from liveclaim.collector.report import SHOPPING, find_sessions, pop_change


def pinned_intervals(changes: list[tuple[int, str | None]], end_ms: int) -> dict[str, list[list[int]]]:
    """Product id -> [start, end] intervals its card was on screen, from (time, product or None) changes."""
    out: dict[str, list[list[int]]] = {}
    if not changes:
        return out
    changes = sorted(changes, key=lambda c: c[0])
    for (t, pid), (t_next, _) in zip(changes, [*changes[1:], (end_ms, None)], strict=True):
        if pid is not None and t_next > t:
            spans = out.setdefault(pid, [])
            if spans and spans[-1][1] == t:  # the same card re-pinned: extend
                spans[-1][1] = t_next
            else:
                spans.append([t, t_next])
    return out


UNIT = r"(?:ml|g|gr|gram|gam|l|kg|oz|mg)"
SIZE = re.compile(rf"\b\d+(?:[.,]\d+)?\s*{UNIT}\b(?:\s*/\s*\d+(?:[.,]\d+)?\s*{UNIT}\b)*", re.IGNORECASE)


def size_free(name: str) -> str:
    """A catalog name without its volumes, weights and punctuation ("Cleanser 236ml" and "Cleanser 88ml," give the same)."""
    return " ".join(re.sub(r"[^\w\s?]", " ", SIZE.sub(" ", name.lower())).split())


def size_variants(products: list[tuple[str, str]]) -> dict[str, str]:
    """(code, name) of a catalog -> code of the first entry whose name is the same once sizes are removed.

    Guideline v15 §2.5: a mix-up between entries of one line that differ only in size counts as right when T3 and
    T5 are scored. Entries without a name ("?") stand alone, since nothing shows they are the same product."""
    first: dict[str, str] = {}
    out = {}
    for code, name in products:
        key = size_free(name or "")
        if key.strip("? ") and SIZE.search(name):
            out[code] = first.setdefault(key, code)
    return out


def same_product(a: str, b: str, variants: dict[str, str]) -> bool:
    return variants.get(a, a) == variants.get(b, b)


def nearest_keyframe(keyframes: list[dict], ms: int) -> str | None:
    if not keyframes:
        return None
    times = [k["session_ms"] for k in keyframes]
    i = bisect.bisect_left(times, ms)
    best = min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - ms))
    return keyframes[best]["file"]


def build_catalog(session_dir: Path, products: ProductCatalog) -> dict:
    manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    start = manifest["started_ms"]
    end = int(manifest["duration_s"] * 1000)
    first_seen: dict[str, int] = {}
    mentions: dict[str, int] = {}
    changes: list[tuple[int, str | None]] = []
    with gzip.open(session_dir / "events.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["method"] != SHOPPING or not rec.get("data"):
                continue
            t = rec["recv_ms"] - start
            for pid, _kind in product_mentions(rec["data"]):
                first_seen.setdefault(pid, t)
                mentions[pid] = mentions.get(pid, 0) + 1
            is_pop, pid = pop_change(rec["data"])
            if is_pop:
                changes.append((t, pid))
                if pid:
                    first_seen.setdefault(pid, t)
    pins = pinned_intervals(changes, end)
    kf_path = session_dir / "keyframes.jsonl"
    keyframes = [json.loads(line) for line in kf_path.open(encoding="utf-8")] if kf_path.exists() else []
    items = []
    for code, pid in enumerate(sorted(first_seen, key=first_seen.get), start=1):
        p = products.get(pid)
        spans = pins.get(pid, [])
        longest = max(spans, key=lambda s: s[1] - s[0], default=None)
        items.append({
            "code": f"P{code:02d}", "product_id": pid,
            "name": p.name if p else None, "shop_name": p.shop_name if p else None,
            "categories": p.categories if p else [], "domain_class": p.domain_class if p else "unknown",
            "price": p.price if p else None,
            "first_seen_ms": first_seen[pid], "mentions": mentions.get(pid, 0),
            "pinned_ms": sum(e - s for s, e in spans), "pinned": spans,
            "keyframe": nearest_keyframe(keyframes, (longest[0] + longest[1]) // 2) if longest else None,
        })
    return {"session_id": manifest["session_id"], "channel_code": manifest["channel_code"],
            "group": manifest["group"], "duration_ms": end, "products": items}


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/derived/catalog"))
    ap.add_argument("--cache", type=Path, default=Path("data/catalog/products.jsonl"))
    ap.add_argument("--no-lookup", action="store_true", help="do not fetch product pages missing from the cache")
    args = ap.parse_args()
    products = ProductCatalog(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    for session_dir in find_sessions(args.paths):
        catalog = build_catalog(session_dir, products)
        missing = [p["product_id"] for p in catalog["products"] if p["name"] is None]
        if missing and not args.no_lookup:
            await products.ensure(missing)
            catalog = build_catalog(session_dir, products)
        (args.out / f"{catalog['session_id']}.json").write_text(
            json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
        known = sum(p["name"] is not None for p in catalog["products"])
        pinned = sum(1 for p in catalog["products"] if p["pinned"])
        print(f"{catalog['session_id']}: {len(catalog['products'])} products ({known} named, {pinned} pinned)")


if __name__ == "__main__":
    asyncio.run(main())
