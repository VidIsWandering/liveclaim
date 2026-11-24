"""Which recorded chat events are comments made during the recording (docs/04-he-thong.md §10).

On connecting, and again on reconnecting, TikTok sends recent comments along with new ones. Measured over the archive
on 24/11/2026: 2.2% of chat events repeat a msgId already received and 2.8% were created before the recording started.
Both arrive at the moment of (re)connecting, so read by arrival time they sit beside speech they were not written to,
and a repeat counts one viewer twice. The raw events keep everything; readers skip both with `CommentFilter`.
"""

from __future__ import annotations

BEFORE_MARGIN_MS = 5_000  # clock skew between TikTok's createTime and our recv_ms


class CommentFilter:
    """Feed the chat events of one session in arrival order; `skip` names why one is not a comment of the recording."""

    def __init__(self, started_ms: int):
        self.started_ms = started_ms
        self.seen: set[str] = set()

    def skip(self, data: dict) -> str | None:
        common = data.get("common") or {}
        msg_id = common.get("msgId")
        if msg_id:
            if msg_id in self.seen:
                return "repeat"
            self.seen.add(msg_id)
        try:
            created = int(common.get("createTime") or 0)
        except (TypeError, ValueError):
            created = 0
        if created and created < self.started_ms - BEFORE_MARGIN_MS:
            return "before"
        return None
