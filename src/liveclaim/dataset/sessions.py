"""Which recorded sessions count as usable data (decisions of 18/10/2026 in docs/quyet-dinh.md).

A session is usable when it lasts at least 20 minutes, its product-card screening does not put it
out of domain (share below 50%), and, when the screening could not decide, its channel has not been
judged out of domain. Two judgments were made by hand and are listed here with their reason.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from liveclaim.collector.screening import is_off_domain

MIN_MINUTES = 20
SESSION_MIN_SHARE = 0.5
SCREENED_OUT = {"CH33": "sells seedlings (14/10); removed from the channel list"}
VERIFIED_IN_DOMAIN = {"CH92_20261017T135702Z": "whitening cream, checked with ASR (17/10); the channel sold lipstick on 18/10"}


@dataclass(frozen=True)
class Session:
    id: str
    code: str
    group: str
    minutes: float
    share: float | None  # in-domain share from screening.json; None when undetermined
    path: Path


def load_sessions(root: Path) -> list[Session]:
    out = []
    for manifest in sorted(root.glob("*/manifest.json")):
        d = manifest.parent
        m = json.loads(manifest.read_text(encoding="utf-8"))
        scr = json.loads((d / "screening.json").read_text(encoding="utf-8")) if (d / "screening.json").exists() else {}
        share = scr.get("in_domain_share") if scr.get("verdict_ok", True) else None
        out.append(Session(d.name, m["channel_code"], m["group"], (m.get("duration_s") or 0) / 60, share, d))
    return out


def off_domain_channels(sessions: list[Session]) -> set[str]:
    shares = defaultdict(list)
    for s in sessions:
        if s.share is not None and s.minutes >= MIN_MINUTES:
            shares[s.code].append(s.share)
    return {code for code, values in shares.items() if is_off_domain(values)} | set(SCREENED_OUT)


def usable(sessions: list[Session]) -> list[Session]:
    off = off_domain_channels(sessions)
    keep = []
    for s in sessions:
        if s.minutes < MIN_MINUTES or (s.share is not None and s.share < SESSION_MIN_SHARE):
            continue
        if s.share is None and s.code in off and s.id not in VERIFIED_IN_DOMAIN:
            continue
        keep.append(s)
    return keep
