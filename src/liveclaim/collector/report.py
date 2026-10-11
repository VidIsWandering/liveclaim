"""Summarize recorded sessions: volume, comments, products shown and their skincare share.

    uv run python -m liveclaim.collector.report data/staging [more dirs or session dirs...]

The skincare share is what channel selection needs (most products in scope, docs/02-du-lieu.md).
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from liveclaim.collector.products import IN_DOMAIN, POP, ProductCatalog, product_mentions

SHOPPING = "WebcastOecLiveShoppingMessage"
CHAT = "WebcastChatMessage"


@dataclass
class SessionSummary:
    session_id: str
    channel_code: str
    group: str
    duration_min: float
    end_reason: str
    video_gb: float
    comments: int
    products: Counter = field(default_factory=Counter)  # product_id -> mentions
    popped: Counter = field(default_factory=Counter)  # product_id -> pop events
    pop_ms: Counter = field(default_factory=Counter)  # product_id -> ms its card was shown on screen


def pop_change(data: dict) -> tuple[bool, str | None]:
    """Whether a live-shopping message changes the product card on screen, and to which product
    (None: card closed)."""
    if data.get("actionType") == 1 and (data.get("popProduct") or {}).get("productId"):
        return True, data["popProduct"]["productId"]
    if data.get("actionType") == 2:
        return True, None
    card = ((data.get("oecLiveShoppingMessageV2") or {}).get("commerceInfo") or {}).get("popCardInfo") or {}
    if card.get("popProductId"):
        return True, card["popProductId"]
    return False, None


def summarize(session_dir: Path) -> SessionSummary | None:
    manifest_path = session_dir / "manifest.json"
    events_path = session_dir / "events.jsonl.gz"
    if not manifest_path.exists() or not events_path.exists():
        return None
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    s = SessionSummary(
        session_id=m["session_id"], channel_code=m["channel_code"], group=m["group"],
        duration_min=round(m["duration_s"] / 60, 1), end_reason=m["end_reason"],
        video_gb=round(sum(p["size"] for p in m["video_parts"]) / 1e9, 2),
        comments=m["events"]["by_method"].get(CHAT, 0),
    )
    changes: list[tuple[int, str | None]] = []
    with gzip.open(events_path, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["method"] != SHOPPING or not rec["data"]:
                continue
            for pid, kind in product_mentions(rec["data"]):
                s.products[pid] += 1
                if kind == POP:
                    s.popped[pid] += 1
            is_pop, pid = pop_change(rec["data"])
            if is_pop:
                changes.append((rec["recv_ms"], pid))
    changes.sort(key=lambda c: c[0])
    end_ms = m["started_ms"] + int(m["duration_s"] * 1000)
    for (t, pid), (t_next, _) in zip(changes, [*changes[1:], (end_ms, None)]):
        if pid is not None and t_next > t:
            s.pop_ms[pid] += t_next - t
    return s


def find_sessions(paths: list[Path]) -> list[Path]:
    found = []
    for p in paths:
        found += [p] if (p / "manifest.json").exists() else sorted(d.parent for d in p.glob("*/manifest.json"))
    return found


def popped_time_share(pop_ms: Counter, catalog: ProductCatalog) -> tuple[float | None, Counter, float, float]:
    """In-domain share of the time product cards were on screen: (share over classified time,
    minutes per class, classified minutes, total popped minutes)."""
    minutes: Counter = Counter()
    for pid, ms in pop_ms.items():
        product = catalog.get(pid)
        minutes[product.domain_class if product else "unknown"] += ms / 60000
    total = sum(minutes.values())
    known = total - minutes["unknown"]
    share = sum(minutes[c] for c in IN_DOMAIN) / known if known else None
    return share, minutes, known, total


def domain_share(product_ids, catalog: ProductCatalog) -> tuple[float | None, Counter]:
    classes = Counter(catalog.get(pid).domain_class for pid in product_ids if catalog.get(pid))
    known = sum(n for c, n in classes.items() if c != "unknown")
    share = sum(classes[c] for c in IN_DOMAIN) / known if known else None
    return share, classes


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--catalog", type=Path, default=Path("data/catalog/products.jsonl"))
    ap.add_argument("--products", action="store_true", help="list the products of each session")
    args = ap.parse_args()

    summaries = [s for s in map(summarize, find_sessions(args.paths)) if s]
    catalog = ProductCatalog(args.catalog)
    await catalog.ensure(pid for s in summaries for pid in s.products)

    print(f"{'session':<24}{'group':<9}{'min':>6}{'end':>12}{'GB':>6}{'cmts':>6}{'prods':>6}{'popped':>7}{'in-domain':>10}")
    for s in summaries:
        share, classes = domain_share(s.products, catalog)
        share_txt = f"{share:.0%}" if share is not None else "-"
        print(f"{s.session_id:<24}{s.group:<9}{s.duration_min:>6}{s.end_reason:>12}{s.video_gb:>6}"
              f"{s.comments:>6}{len(s.products):>6}{len(s.popped):>7}{share_txt:>10}  {dict(classes)}")
        if args.products:
            for pid, n in s.products.most_common():
                p = catalog.get(pid)
                star = "*" if pid in s.popped else " "
                print(f"     {star}{p.domain_class:<10} {(p.name or p.error or '')[:70]} | {p.shop_name or ''}")
    total_min = sum(s.duration_min for s in summaries)
    print(f"\n{len(summaries)} sessions, {total_min / 60:.1f} h recorded, "
          f"{sum(s.video_gb for s in summaries):.1f} GB video, {sum(s.comments for s in summaries)} comments")


if __name__ == "__main__":
    asyncio.run(main())
