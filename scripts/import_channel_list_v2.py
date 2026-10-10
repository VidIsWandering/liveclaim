"""Merge the second candidate workbook (evening lives, 18-24h) into private/channels/candidates.csv.

Rows give either a TikTok username or only a shop/brand name. When the source URL carries a
TikTok user id (FastMoss influencer pages, Kalodata creator pages), the real username is
resolved from that id instead of trusting the listed one. Shop names without a username are
written to private/channels/unresolved_names.csv for a later lookup.

    uv run --group tools python scripts/import_channel_list_v2.py \
        private/channels/danh_sach_tong_hop_kenh_skincare_live_buoi_toi_18-24.xlsx
"""

import asyncio
import csv
import re
import sys
from pathlib import Path

import openpyxl
from TikTokLive.client.web.web_client import TikTokWebClient

CANDIDATES = Path("private/channels/candidates.csv")
UNRESOLVED = Path("private/channels/unresolved_names.csv")
FIELDS = ["username", "group", "evidence", "products", "live_hours_hint", "notes", "source_url", "source_list"]
USERNAME = re.compile(r"^[A-Za-z0-9._]{2,24}$")
USER_ID_URL = re.compile(r"(?:influencer/detail/|creator/detail\?id=)(\d{15,20})")


def group_of(label: str) -> str:
    label = label.lower()
    if label.startswith("koc"):
        return "koc"
    if "chính hãng" in label or "nhãn hàng" in label or "chuỗi" in label or "nhà bán lớn" in label:
        return "official"  # brand stores and large authorized multi-brand chains (mall)
    return "seller"


async def resolve_user_id(web: TikTokWebClient, user_id: str) -> str | None:
    try:
        return await web.fetch_user_unique_id(int(user_id))
    except Exception as exc:
        print(f"  could not resolve {user_id}: {type(exc).__name__}")
        return None


async def main(src: Path) -> None:
    ws = openpyxl.load_workbook(src, read_only=True).worksheets[0]
    rows = [r for r in ws.iter_rows(min_row=5, values_only=True) if r and r[0]]
    existing = list(csv.DictReader(CANDIDATES.open(encoding="utf-8")))
    for row in existing:
        row.setdefault("source_list", "list1")
        row["source_list"] = row["source_list"] or "list1"
    known = {r["username"]: r for r in existing}

    web = TikTokWebClient()
    added, unresolved = [], []
    try:
        for name, display, group, products, hours, shop, level, url, notes in (r[:9] for r in rows):
            name, url = str(name).strip(), str(url or "")
            m = USER_ID_URL.search(url)
            # FastMoss influencer ids on shop-name rows belong to the KOC whose cart listed the shop.
            resolved = await resolve_user_id(web, m.group(1)) if m and USERNAME.match(name) else None
            await asyncio.sleep(1.0)
            username = (resolved or (name if USERNAME.match(name) else "")).lower()
            if resolved and resolved.lower() != name.lower():
                print(f"  {name!r} is actually @{resolved} (from user id)")
            if not username:
                unresolved.append({"name": name, "group": group_of(str(group)), "products": products, "source_url": url})
                continue
            if username in known:
                known[username]["source_list"] = "list1+list2"
                continue
            row = {
                "username": username, "group": group_of(str(group)), "evidence": f"list2_level_{str(level)[:1]}",
                "products": products, "live_hours_hint": hours, "notes": notes, "source_url": url,
                "source_list": "list2",
            }
            known[username] = row
            added.append(username)
    finally:
        await web.close()

    with CANDIDATES.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(known.values())
    with UNRESOLVED.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "group", "products", "source_url"])
        w.writeheader()
        w.writerows(unresolved)
    print(f"added {len(added)} new usernames: {', '.join(added)}")
    print(f"{len(unresolved)} shop names without a username -> {UNRESOLVED}")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
