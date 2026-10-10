"""Decode raw webcast messages into anonymized, JSON-ready dicts.

TikTokLive's event classes (e.g. ``CommentEvent``) fail in ``to_dict()`` under betterproto2,
so payloads are re-parsed with the plain protobuf class each event class derives from.
"""

from __future__ import annotations

import time
from typing import Any

import betterproto2
from TikTokLive.events.base_event import BaseEvent
from TikTokLive.events.proto_events import EVENT_MAPPINGS

from liveclaim.collector.anonymize import Anonymizer


def _proto_class(method: str) -> type[betterproto2.Message] | None:
    event_cls = EVENT_MAPPINGS.get(method)
    if event_cls is None:
        return None
    for base in event_cls.__mro__[1:]:
        if issubclass(base, betterproto2.Message) and not issubclass(base, BaseEvent):
            return base
    return None


_PROTO_BY_METHOD = {method: _proto_class(method) for method in EVENT_MAPPINGS}


def decode_message(method: str, payload: bytes, anon: Anonymizer) -> dict[str, Any]:
    """One archive record per webcast message: receive time, method, size, decoded data.

    ``data`` is None when the method is unknown to TikTokLive or fails to parse; the raw
    payload is deliberately not kept because it may carry viewer identities.
    """
    record: dict[str, Any] = {
        "recv_ms": int(time.time() * 1000),
        "method": method,
        "size": len(payload),
        "data": None,
    }
    cls = _PROTO_BY_METHOD.get(method)
    if cls is None:
        record["error"] = "unknown_method"
        return record
    try:
        record["data"] = anon.scrub(cls().parse(payload).to_dict())
    except Exception as exc:  # schema drift in the reverse-engineered protos
        record["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return record
