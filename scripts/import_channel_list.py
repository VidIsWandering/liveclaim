"""Convert the hand-collected candidate channel workbook into the canonical candidates CSV.

The workbook and the CSV both name real TikTok accounts, so they live under ``private/``
(git-ignored). Usage::

    uv run --group tools python scripts/import_channel_list.py \
        private/channels/danh_sach_kenh_skincare_tiktokshop.xlsx private/channels/candidates.csv
"""

import csv
import sys
from pathlib import Path

import openpyxl

GROUPS = {"Chính hãng": "official", "KOC": "koc", "Nhà bán nhỏ": "seller"}


def evidence_level(text: str) -> str:
    text = text.lower()
    if "live" in text and "lịch sử" in text:
        return "live_history"
    if "dự kiến" in text:
        return "guessed_handle"
    if "shop" in text and "sản phẩm" in text:
        return "shop_evidence"
    return "brand_source"


def main(src: Path, dst: Path) -> None:
    wb = openpyxl.load_workbook(src, read_only=True)
    rows = list(wb.worksheets[0].iter_rows(min_row=2, values_only=True))
    evidence = {
        r[0]: (r[2] or "", r[3] or "")
        for r in wb.worksheets[2].iter_rows(min_row=2, values_only=True)
        if r[0]
    }
    seen: set[str] = set()
    with dst.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["username", "group", "evidence", "products", "live_hours_hint", "notes", "source_url"])
        for username, group, products, hours, notes in rows:
            if not username:
                continue
            handle = username.strip().lstrip("@").lower()
            if handle in seen:
                continue
            seen.add(handle)
            level, url = evidence.get(username, ("", ""))
            w.writerow([handle, GROUPS.get(group, group), evidence_level(level), products, hours, notes, url])
    print(f"wrote {len(seen)} candidates to {dst}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
