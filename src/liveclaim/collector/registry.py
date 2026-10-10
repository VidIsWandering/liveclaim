"""Stable channel codes (CH01, CH02, ...) so recorded data never carries real account names.

The username -> code table is private (git-ignored); everything under data/ uses codes only.
"""

from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path

FIELDS = ["code", "username", "group", "assigned_at"]


class ChannelRegistry:
    def __init__(self, path: Path):
        self.path = path
        self._by_username: dict[str, dict[str, str]] = {}
        if path.exists():
            with path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self._by_username[row["username"]] = row

    def code_for(self, username: str, group: str) -> str:
        """Return the channel's code, assigning the next free one on first use."""
        row = self._by_username.get(username)
        if row is not None and group and row["group"] != group:  # regrouped in the channel list
            row["group"] = group
            self._save()
        if row is None:
            n = 1 + max((int(r["code"][2:]) for r in self._by_username.values()), default=0)
            row = {
                "code": f"CH{n:02d}",
                "username": username,
                "group": group,
                "assigned_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            self._by_username[username] = row
            self._save()
        return row["code"]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(sorted(self._by_username.values(), key=lambda r: r["code"]))
        tmp.replace(self.path)
