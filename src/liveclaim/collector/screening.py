"""Score finished sessions by the share of in-domain products, and judge channels by it.

Each finished session gets a ``screening.json`` next to its manifest. A channel is skipped by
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
from liveclaim.collector.report import domain_share, summarize

SCREENING_FILE = "screening.json"
MIN_KNOWN_PRODUCTS = 3  # fewer classified products than this says nothing about a channel
RESCREEN_AFTER_S = 1800  # sessions with unclassified products are scored again once lookups were retried
MAX_SCREENINGS = 3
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
                unknown = previous.get("classes", {}).get("unknown", 0)
                age = time.time() - (session_dir / SCREENING_FILE).stat().st_mtime
                if not unknown or age < RESCREEN_AFTER_S or previous.get("screenings", 1) >= MAX_SCREENINGS:
                    continue
            summary = summarize(session_dir)
            if summary is None:
                continue
            await catalog.ensure(summary.products)
            share, classes = domain_share(summary.products, catalog)
            known = sum(n for c, n in classes.items() if c != "unknown")
            result = {
                "session_id": summary.session_id,
                "channel_code": summary.channel_code,
                "duration_min": summary.duration_min,
                "products": len(summary.products),
                "known_products": known,
                "in_domain_share": share,
                "classes": dict(classes),
                "screenings": (previous or {}).get("screenings", 0) + 1,
            }
            (session_dir / SCREENING_FILE).write_text(json.dumps(result, indent=1), encoding="utf-8")
            log.info("screened %s: %s in-domain over %d products %s", summary.session_id,
                     f"{share:.0%}" if share is not None else "n/a", known, dict(classes))
            scored += 1
    return scored


def channel_shares(roots: list[Path], counted_min_seconds: int) -> dict[str, list[float]]:
    shares: dict[str, list[float]] = defaultdict(list)
    for root in roots:
        for path in root.glob(f"*/{SCREENING_FILE}"):
            s = json.loads(path.read_text(encoding="utf-8"))
            if (s["in_domain_share"] is not None and s["known_products"] >= MIN_KNOWN_PRODUCTS
                    and s["duration_min"] * 60 >= counted_min_seconds):
                shares[s["channel_code"]].append(s["in_domain_share"])
    return shares


def is_off_domain(shares: list[float]) -> bool:
    if not shares:
        return False
    mean = sum(shares) / len(shares)
    return mean < (FIRST_SESSION_MIN_SHARE if len(shares) == 1 else MIN_SHARE)
