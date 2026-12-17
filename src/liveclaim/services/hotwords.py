"""Hotwords for T1 from a session's product catalog (docs/models.md)."""

from __future__ import annotations


def catalog_hotwords(catalog: dict) -> list[str]:
    """Brand and product-line words from the catalog names, upper case: the Latin-script words that
    the ASR otherwise spells out letter by letter."""
    words = set()
    for product in catalog.get("products", []):
        name = (product.get("name") or "").replace("(", " ").replace(")", " ")
        words |= {part.upper() for part in name.split() if part.isascii() and part.isalpha() and len(part) >= 4}
    return sorted(words)
