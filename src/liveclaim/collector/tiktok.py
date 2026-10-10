"""Thin wrapper over TikTokLive's web routes: who is live, and which streams they expose.

Only public, logged-out endpoints are used (the same data any viewer's browser sees).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from TikTokLive.client.errors import UserNotFoundError
from TikTokLive.client.web.routes.fetch_room_id_api import FetchRoomIdAPIRoute
from TikTokLive.client.web.web_client import TikTokWebClient

# liveRoom.status values observed on the /api-live/user/room endpoint.
ROOM_STATUS_LIVE = 2
ROOM_STATUS_ENDED = 4


@dataclass
class StreamVariant:
    """One pull stream of a live room, e.g. quality ``hd`` (720p) or ``sd``."""

    quality: str
    flv_url: str | None
    hls_url: str | None
    resolution: str | None
    bitrate_bps: int | None
    vcodec: str | None


@dataclass
class RoomStatus:
    username: str
    exists: bool
    live: bool = False
    user_id: str | None = None
    nickname: str | None = None
    verified: bool | None = None
    followers: int | None = None
    room_id: str | None = None
    title: str | None = None
    viewers: int | None = None
    started_at: int | None = None  # epoch seconds
    variants: list[StreamVariant] = field(default_factory=list)
    error: str | None = None

    def to_record(self, *, with_urls: bool = False) -> dict[str, Any]:
        """Serializable dict; stream URLs are signed and short-lived, so dropped by default."""
        rec = asdict(self)
        if not with_urls:
            for v in rec["variants"]:
                v.pop("flv_url"), v.pop("hls_url")
        return rec

    def best_variant(self, preferred: tuple[str, ...] = ("sd", "ld", "hd", "origin")) -> StreamVariant | None:
        by_quality = {v.quality: v for v in self.variants if v.flv_url or v.hls_url}
        for q in preferred:
            if q in by_quality:
                return by_quality[q]
        return next(iter(by_quality.values()), None)


def parse_stream_variants(stream_data: str | None) -> list[StreamVariant]:
    """Parse the JSON string at ``liveRoom.streamData.pull_data.stream_data``."""
    if not stream_data:
        return []
    try:
        data = json.loads(stream_data).get("data", {})
    except (json.JSONDecodeError, AttributeError):
        return []
    variants = []
    for quality, entry in data.items():
        main = (entry or {}).get("main") or {}
        try:
            params = json.loads(main.get("sdk_params") or "{}")
        except json.JSONDecodeError:
            params = {}
        variants.append(
            StreamVariant(
                quality=quality,
                flv_url=main.get("flv") or None,
                hls_url=main.get("hls") or None,
                resolution=params.get("resolution") or None,
                bitrate_bps=params.get("v_rtbitrate") or params.get("vbitrate") or None,
                vcodec=params.get("VCodec") or None,
            )
        )
    return variants


def parse_room_status(username: str, payload: dict[str, Any]) -> RoomStatus:
    data = payload.get("data") or {}
    user = data.get("user") or {}
    room = data.get("liveRoom") or {}
    stats = room.get("liveRoomStats") or {}
    pull = (room.get("streamData") or {}).get("pull_data") or {}
    live = room.get("status") == ROOM_STATUS_LIVE
    return RoomStatus(
        username=username,
        exists=bool(user),
        live=live,
        user_id=user.get("id"),
        nickname=user.get("nickname"),
        verified=user.get("verified"),
        followers=(data.get("stats") or {}).get("followerCount"),
        room_id=user.get("roomId") or None,
        title=room.get("title") or None,
        viewers=stats.get("userCount"),
        started_at=room.get("startTime") or None,
        variants=parse_stream_variants(pull.get("stream_data")) if live else [],
    )


async def fetch_room_status(web: TikTokWebClient, username: str) -> RoomStatus:
    """Look up a creator's profile and live room. Never raises for a missing user."""
    try:
        payload = await FetchRoomIdAPIRoute.fetch_user_room_data(web=web, unique_id=username)
    except UserNotFoundError:
        return RoomStatus(username=username, exists=False, error="user_not_found")
    except Exception as exc:  # network errors, blocks, schema drift
        return RoomStatus(username=username, exists=False, error=f"{type(exc).__name__}: {exc}")
    return parse_room_status(username, payload)
