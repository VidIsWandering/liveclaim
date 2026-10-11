"""Merge the third candidate workbook (KOC / small sellers) into private/channels/candidates.csv.

Columns: Username | Nhóm dự kiến | Loại sản phẩm | Đang LIVE hiện tại? | Bằng chứng | Nguồn | Ghi chú.
Listed handles are cross-checked against TikTok: FastMoss influencer pages carry the user id
(resolved to the real handle), FastMoss live pages carry a room id (its owner is looked up when
TikTok still serves that room's info). Mismatches are reported, and the verified handle wins.

    uv run --group tools python scripts/import_channel_list_v3.py \
        private/channels/danh_sach_30_kenh_KOC_nha_ban_live_skincare.xlsx
"""

import asyncio
import csv
import re
import sys
from pathlib import Path

import openpyxl
from TikTokLive.client.web.web_client import TikTokWebClient
from TikTokLive.client.web.web_settings import WebDefaults

CANDIDATES = Path("private/channels/candidates.csv")
FIELDS = ["username", "group", "evidence", "products", "live_hours_hint", "notes", "source_url", "source_list"]
USER_ID_URL = re.compile(r"influencer/detail/(\d{15,20})")
ROOM_ID_URL = re.compile(r"live/detail/(\d{15,20})")


def group_of(label: str) -> str:
    label = label.lower().strip()
    if label.startswith("nhà bán"):
        return "seller"
    if "koc" in label or "creator" in label:
        return "koc"
    return "official"


async def verified_handle(web: TikTokWebClient, url: str) -> str | None:
    try:
        if m := USER_ID_URL.search(url):
            return (await web.fetch_user_unique_id(int(m.group(1)))).lower()
        if m := ROOM_ID_URL.search(url):
            resp = await web.get(url=WebDefaults.tiktok_webcast_url + "/room/info/",
                                 extra_params={"room_id": m.group(1)})
            owner = ((resp.json().get("data") or {}).get("owner") or {}).get("display_id")
            return owner.lower() if owner else None
    except Exception as exc:
        print(f"  lookup failed for {url}: {type(exc).__name__}")
    return None


async def main(src: Path) -> None:
    rows = [r for r in openpyxl.load_workbook(src, read_only=True).worksheets[0].iter_rows(min_row=2, values_only=True)
            if r and r[0]]
    existing = list(csv.DictReader(CANDIDATES.open(encoding="utf-8")))
    known = {r["username"]: r for r in existing}
    added, mismatched = [], []
    web = TikTokWebClient()
    try:
        for username, group, products, _live, evidence, url, notes in (r[:7] for r in rows):
            listed = str(username).strip().lstrip("@").lower()
            real = await verified_handle(web, str(url or ""))
            await asyncio.sleep(1.0)
            if real and real != listed:
                mismatched.append(f"{listed} -> {real}")
            handle = real or listed
            if handle in known:
                if "list3" not in known[handle].get("source_list", ""):
                    known[handle]["source_list"] = (known[handle].get("source_list") or "") + "+list3"
                continue
            known[handle] = {
                "username": handle, "group": group_of(str(group)),
                "evidence": "list3_verified_owner" if real else "list3_listed",
                "products": products, "live_hours_hint": "", "notes": f"{evidence} | {notes}",
                "source_url": url, "source_list": "list3",
            }
            added.append(handle)
    finally:
        await web.close()
    with CANDIDATES.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(known.values())
    print(f"added {len(added)}: {', '.join(added)}")
    print(f"handle corrections: {mismatched or 'none'}")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
