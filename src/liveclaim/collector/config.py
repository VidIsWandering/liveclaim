"""Collector settings, read from the environment (.env) with sensible local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class CollectorConfig:
    staging_dir: Path  # sessions being recorded / awaiting post-processing (fast WSL disk)
    archive_dir: Path  # finished sessions (D: drive, see docs/architecture.md)
    channels_dir: Path  # private channel lists and code registry
    catalog_path: Path  # public product details cache (name, shop, TikTok Shop category)
    anon_salt: str
    euler_api_key: str | None

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> CollectorConfig:
        load_dotenv(env_file)
        return cls(
            staging_dir=Path(os.environ.get("LIVECLAIM_STAGING_DIR", "data/staging")),
            archive_dir=Path(os.environ.get("LIVECLAIM_ARCHIVE_DIR", "/mnt/d/liveclaim/sessions")),
            channels_dir=Path(os.environ.get("LIVECLAIM_CHANNELS_DIR", "private/channels")),
            catalog_path=Path(os.environ.get("LIVECLAIM_CATALOG", "data/catalog/products.jsonl")),
            anon_salt=os.environ.get("LIVECLAIM_ANON_SALT", ""),
            euler_api_key=os.environ.get("EULER_API_KEY") or None,
        )
