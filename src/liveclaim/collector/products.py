"""Products shown in a live: ids from live-shopping events, details from public product pages.

Live-shopping events (``WebcastOecLiveShoppingMessage``) carry product ids only. The public
TikTok Shop product page (``shop-vn.tiktok.com/pdp/<id>``) gives the name, shop and the
TikTok Shop category path, which decides whether a product is in the skincare domain.
Product data is public and identity-free; it is cached in ``data/catalog/products.jsonl``.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

PDP_URL = "https://shop-vn.tiktok.com/pdp/{id}"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/140.0 Safari/537.36"
)

# Level-2 TikTok Shop categories under "Chăm sóc sắc đẹp & Chăm sóc cá nhân".
DOMAIN_CLASSES = {
    "Dưỡng da": "skincare",
    "Đồ tắm & Chăm sóc cơ thể": "bodycare",
    "Trang điểm": "makeup",
    "Chăm sóc tóc": "haircare",
    "Nước hoa": "fragrance",
}
# Thông tư 06/2011 cosmetics for facial and body skin (docs/02-du-lieu.md §1).
IN_DOMAIN = {"skincare", "bodycare"}
# TikTok Shop files makeup removers (micellar water, cleansing oil) under "Trang điểm > Tẩy trang";
# the project scope counts them as skincare.
SKINCARE_EXCEPTIONS = {("Trang điểm", "Tẩy trang")}

# How a live-shopping event mentions a product.
POP, HOT, BAG = "pop", "hot", "bag"

BLOCKED = "blocked"  # TikTok served its "Security Check" page: rate limited, try again later
RETRY_AFTER_S = 1800
MAX_ATTEMPTS = 3
BLOCK_COOLDOWN_S = 600  # after a "Security Check", no process fetches product pages for this long


@dataclass
class Product:
    product_id: str
    name: str | None = None
    shop_name: str | None = None
    seller_id: str | None = None
    categories: list[str] = field(default_factory=list)
    price: str | None = None
    sold_count: int | None = None
    fetched_at: int = 0
    error: str | None = None
    attempts: int = 1

    @property
    def domain_class(self) -> str:
        if self.error or not self.categories:
            return "unknown"
        if tuple(self.categories[1:3]) in SKINCARE_EXCEPTIONS:
            return "skincare"
        if len(self.categories) >= 2 and self.categories[1] in DOMAIN_CLASSES:
            return DOMAIN_CLASSES[self.categories[1]]
        return "other"

    @property
    def in_domain(self) -> bool:
        return self.domain_class in IN_DOMAIN


def product_mentions(event_data: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """Yield (product_id, kind) pairs from one decoded live-shopping message."""
    pop = (event_data.get("popProduct") or {}).get("productId")
    if pop:
        yield pop, POP
    v2 = (event_data.get("oecLiveShoppingMessageV2") or {}).get("commerceInfo") or {}
    card = (v2.get("popCardInfo") or {}).get("popProductId")
    if card:
        yield card, POP
    for info in (v2.get("productInfo") or {}).values():
        if info.get("productId"):
            yield info["productId"], BAG
    for tag in (event_data.get("atmosphereTagInfo") or {}).get("atmosphereTags") or []:
        if tag.get("productId"):
            yield tag["productId"], HOT
    snap = (event_data.get("productSnapShot") or {}).get("productId")
    if snap:
        yield snap, BAG


_CATEGORIES = re.compile(r'"categories":(\[\{"category_id".*?\}\])')
_FIELDS = {
    "name": re.compile(r'"product_name":"((?:[^"\\]|\\.)*)"'),
    "shop_name": re.compile(r'"shop_name":"((?:[^"\\]|\\.)*)"'),
    "seller_id": re.compile(r'"seller_id":"(\d+)"'),
    "price": re.compile(r'"real_price":"((?:[^"\\]|\\.)*)"'),
    "sold_count": re.compile(r'"sold_count":"?(\d+)'),
}


def parse_product_page(product_id: str, html: str) -> Product:
    p = Product(product_id=product_id, fetched_at=int(time.time()))
    if "<title>Security Check</title>" in html:
        p.error = BLOCKED
        return p
    for key, pattern in _FIELDS.items():
        m = pattern.search(html)
        if m:
            value = json.loads(f'"{m.group(1)}"') if key not in ("sold_count",) else int(m.group(1))
            setattr(p, key, value)
    m = _CATEGORIES.search(html)
    if m:
        try:
            cats = sorted(json.loads(m.group(1)), key=lambda c: c.get("level", 0))
            p.categories = [c["category_name"] for c in cats]
        except (json.JSONDecodeError, KeyError):
            pass
    if p.name is None:
        p.error = "no_product_data"
    return p


class ProductCatalog:
    """Product details keyed by id, cached on disk; fetches politely (one page at a time)."""

    def __init__(self, cache_path: Path, delay_s: float = 3.0):
        self.cache_path = cache_path
        self.delay_s = delay_s
        self._products: dict[str, Product] = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                self._remember(Product(**json.loads(line)))

    def _remember(self, product: Product) -> None:
        """Keep the newest record, except that a failed lookup never replaces a successful one
        (several processes share the append-only cache, and one may be rate limited)."""
        known = self._products.get(product.product_id)
        if known is not None and known.error is None and product.error is not None:
            return
        self._products[product.product_id] = product

    def get(self, product_id: str) -> Product | None:
        return self._products.get(product_id)

    def _needs_fetch(self, pid: str) -> bool:
        p = self._products.get(pid)
        if p is None:
            return True
        return (p.error is not None and p.attempts < MAX_ATTEMPTS
                and time.time() - p.fetched_at > RETRY_AFTER_S)

    @property
    def _cooldown_file(self) -> Path:
        return self.cache_path.with_name(".product_pages_blocked_until")

    def _in_cooldown(self) -> bool:
        try:
            return time.time() < float(self._cooldown_file.read_text())
        except (OSError, ValueError):
            return False

    async def ensure(self, product_ids: Iterable[str]) -> None:
        """Fetch unknown products (and retry failed ones), in the given order (put the products that
        matter most first). A "Security Check" page stops the batch and starts a cooldown shared by
        every process using this cache, so a rate-limited IP does not keep hammering TikTok."""
        missing = [pid for pid in dict.fromkeys(product_ids) if self._needs_fetch(pid)]
        if not missing or self._in_cooldown():
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        headers = {"User-Agent": USER_AGENT, "Accept-Language": "vi-VN,vi;q=0.9"}
        async with httpx.AsyncClient(headers=headers, follow_redirects=True, timeout=20) as client:
            with self.cache_path.open("a", encoding="utf-8") as cache:
                for pid in missing:
                    previous = self._products.get(pid)
                    try:
                        resp = await client.get(PDP_URL.format(id=pid))
                        product = parse_product_page(pid, resp.text)
                    except httpx.HTTPError as exc:
                        product = Product(product_id=pid, fetched_at=int(time.time()), error=type(exc).__name__)
                    if previous is not None and product.error:
                        product.attempts = previous.attempts + 1
                    self._remember(product)
                    cache.write(json.dumps(asdict(product), ensure_ascii=False) + "\n")
                    if product.error == BLOCKED:
                        self._cooldown_file.write_text(str(time.time() + BLOCK_COOLDOWN_S))
                        break
                    await asyncio.sleep(self.delay_s)
