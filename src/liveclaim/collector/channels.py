"""Candidate channel list (real TikTok handles; the file lives under private/)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

GROUPS = ("official", "koc", "seller")


@dataclass(frozen=True)
class Candidate:
    username: str
    group: str
    evidence: str = ""
    products: str = ""
    notes: str = ""


def load_candidates(path: Path) -> list[Candidate]:
    with path.open(newline="", encoding="utf-8") as f:
        return [
            Candidate(
                username=row["username"].strip().lstrip("@").lower(),
                group=row.get("group", "").strip(),
                evidence=row.get("evidence", "").strip(),
                products=row.get("products", "").strip(),
                notes=row.get("notes", "").strip(),
            )
            for row in csv.DictReader(f)
            if row.get("username", "").strip()
        ]
