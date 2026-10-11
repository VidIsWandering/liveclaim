"""Score finished sessions by the share of in-domain products, and judge channels by it.

The share is weighted by how long each product card was shown on screen (what the host is
actually presenting). When most of that time falls on products whose details are unknown, the
session is "undetermined" and does not count; shops that never pop product cards are scored by
counting the products in their cart. Each finished session gets a ``screening.json``. A channel is skipped by
``watch`` once its sessions show too few skincare/bodycare products: below 50% after one
session, or a mean below 70% (the selection criterion in docs/02-du-lieu.md) after two or more.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from pathlib import Path

from liveclaim.collector.products import ProductCatalog
from liveclaim.collector.report import domain_share, popped_time_share, summarize

SCREENING_FILE = "screening.json"
MIN_KNOWN_PRODUCTS = 3  # fewer classified products than this says nothing about a channel
RESCREEN_AFTER_S = 1800  # sessions with unclassified products are scored again once lookups were retried
MAX_SCREENINGS = 3
SCREENING_RULE = 3  # bump when the scoring changes so every session is scored again
# 1: product count; 2: time product cards are on screen, makeup removers count as skincare;
# 3: product cache keeps successful lookups over later failed ones
POPPED_EVIDENCE_MIN = 10  # minutes of product cards on screen needed to weight by time
KNOWN_POPPED_RATIO = 0.5  # share of that time that must be on classified products
FIRST_SESSION_MIN_SHARE = 0.5
MIN_SHARE = 0.7

log = logging.getLogger("collector.screening")


async def screen_pending(roots: list[Path], catalog: ProductCatalog) -> int:
    """Write screening.json for finished sessions that lack one. Returns how many were scored."""
    scored = 0
    for root in roots:
        for manifest in sorted(root.glob("*/manifest.json")):
            session_dir = manifest.parent
            previous = None
            if (session_dir / SCREENING_FILE).exists():
                previous = json.loads((session_dir / SCREENING_FILE).read_text(encoding="utf-8"))
                unknown = previous.get("classes", {}).get("unknown", 0) or previous.get("basis") == "undetermined"
                age = time.time() - (session_dir / SCREENING_FILE).stat().st_mtime
                outdated = previous.get("rule", 1) < SCREENING_RULE
                if not outdated and (not unknown or age < RESCREEN_AFTER_S
                                     or previous.get("screenings", 1) >= MAX_SCREENINGS):
                    continue
            summary = summarize(session_dir)
            if summary is None:
                continue
            # Products shown longest decide the score: look them up first.
            await catalog.ensure([pid for pid, _ in summary.pop_ms.most_common()] + list(summary.products))
            count_share, classes = domain_share(summary.products, catalog)
            known = sum(n for c, n in classes.items() if c != "unknown")
            time_share, minutes, known_min, total_min = popped_time_share(summary.pop_ms, catalog)
            if total_min >= POPPED_EVIDENCE_MIN:
                if known_min >= KNOWN_POPPED_RATIO * total_min:
                    basis, share, verdict_ok = "popped_time", time_share, True
                else:
                    basis, share, verdict_ok = "undetermined", None, False
            else:
                basis, share, verdict_ok = "product_count", count_share, known >= MIN_KNOWN_PRODUCTS
            result = {
                "session_id": summary.session_id,
                "channel_code": summary.channel_code,
                "duration_min": summary.duration_min,
                "products": len(summary.products),
                "known_products": known,
                "in_domain_share": share,
                "basis": basis,
                "verdict_ok": verdict_ok,
                "count_share": count_share,
                "time_share": time_share,
                "popped_minutes": round(total_min, 1),
                "known_popped_minutes": round(known_min, 1),
                "popped_minutes_by_class": {k: round(v, 1) for k, v in minutes.items()},
                "classes": dict(classes),
                "screenings": (previous or {}).get("screenings", 0) + 1,
                "rule": SCREENING_RULE,
            }
            (session_dir / SCREENING_FILE).write_text(json.dumps(result, indent=1), encoding="utf-8")
            log.info("screened %s: %s in-domain (%s; %.0f min of product cards, %d products %s)",
                     summary.session_id, f"{share:.0%}" if share is not None else "n/a", basis, total_min,
                     known, dict(classes))
            scored += 1
    return scored


def channel_shares(roots: list[Path], counted_min_seconds: int) -> dict[str, list[float]]:
    shares: dict[str, list[float]] = defaultdict(list)
    for root in roots:
        for path in root.glob(f"*/{SCREENING_FILE}"):
            s = json.loads(path.read_text(encoding="utf-8"))
            enough = s.get("verdict_ok", s["known_products"] >= MIN_KNOWN_PRODUCTS)
            if s["in_domain_share"] is not None and enough and s["duration_min"] * 60 >= counted_min_seconds:
                shares[s["channel_code"]].append(s["in_domain_share"])
    return shares


def is_off_domain(shares: list[float]) -> bool:
    if not shares:
        return False
    mean = sum(shares) / len(shares)
    return mean < (FIRST_SESSION_MIN_SHARE if len(shares) == 1 else MIN_SHARE)
