"""Turn a recorded session into the time-ordered messages live mode would have produced.

Topics, all keyed by session id so that one session stays in order on one partition:

    lc.session    session start and end, with the catalog reference
    lc.utterance  one VAD utterance: session time span, HDFS path of its 16 kHz audio clip
    lc.keyframe   one keyframe: session time, HDFS path of the image
    lc.comment    one viewer comment: anonymized author id, text
    lc.shopping   product card pinned or closed; products mentioned by cart updates
    lc.room       viewer counts, at most one message every ROOM_EVERY_MS

Media never travels through Kafka (claim-check, docs/04-he-thong.md §1): messages carry HDFS
paths, staged beforehand by `liveclaim.replay.stage`. Every payload has the schema version "v" and
"t_ms", the session time at which live mode emits it; an utterance is emitted when it ends, as a
streaming VAD would. The engine adds "emitted_ms" (wall clock) when it sends a message.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

from liveclaim.collector.comments import CommentFilter
from liveclaim.collector.products import POP, product_mentions
from liveclaim.collector.report import CHAT, SHOPPING, pop_change

SCHEMA_VERSION = 1
HDFS_RAW = "hdfs://namenode:8020/liveclaim/raw"
ROOM = "WebcastRoomUserSeqMessage"
ROOM_EVERY_MS = 10_000
TOPICS = ("lc.session", "lc.utterance", "lc.keyframe", "lc.comment", "lc.shopping", "lc.room")
# Written by the Spark queries, the assessor and the dashboard.
DERIVED_TOPICS = ("lc.transcript", "lc.claim", "lc.verdict", "lc.signal", "lc.alert", "lc.assessment", "lc.review",
                  "lc.vision_request", "lc.vision", "lc.draft_request")


@dataclass(frozen=True)
class Message:
    t_ms: int
    topic: str
    key: str
    payload: dict


def _msg(topic: str, sid: str, t_ms: int, **fields) -> Message:
    return Message(t_ms, topic, sid, {"v": SCHEMA_VERSION, "session_id": sid, "t_ms": t_ms, **fields})


def build_timeline(session_dir: Path, start_ms: int = 0, end_ms: int | None = None) -> list[Message]:
    """All messages of a session between start_ms and end_ms (session time), in emission order."""
    manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    sid = manifest["session_id"]
    duration = int(manifest["duration_s"] * 1000)
    end_ms = duration if end_ms is None else min(end_ms, duration)
    started = manifest["started_ms"]
    raw = f"{HDFS_RAW}/{sid}"
    msgs: list[Message] = []

    for line in (session_dir / "utterances.jsonl").open(encoding="utf-8"):
        u = json.loads(line)
        t = u["session_ms"] + u["duration_ms"]
        msgs.append(_msg("lc.utterance", sid, t, utterance_id=u["utterance_id"], start_ms=u["session_ms"], end_ms=t,
                         audio_path=f"{raw}/audio/{u['utterance_id']}.flac", sample_rate=16000))
    kf_path = session_dir / "keyframes.jsonl"
    for i, line in enumerate(kf_path.open(encoding="utf-8") if kf_path.exists() else []):
        k = json.loads(line)
        msgs.append(_msg("lc.keyframe", sid, k["session_ms"], seq=i, image_path=f"{raw}/{k['file']}"))

    last_room = -ROOM_EVERY_MS
    chats = CommentFilter(started)  # TikTok resends recent comments on (re)connecting
    with gzip.open(session_dir / "events.jsonl.gz", "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            rec = json.loads(line)
            data = rec.get("data")
            if not data:
                continue
            t = rec["recv_ms"] - started
            if rec["method"] == CHAT:
                if chats.skip(data):
                    continue
                author = (data.get("user") or {}).get("anon_id") if isinstance(data.get("user"), dict) else None
                msgs.append(_msg("lc.comment", sid, t, comment_id=f"{sid}:{i}", author=author, text=data.get("content")))
            elif rec["method"] == SHOPPING:
                is_pop, pid = pop_change(data)
                if is_pop:
                    msgs.append(_msg("lc.shopping", sid, t, kind="pop" if pid else "unpop", product_id=pid))
                mentioned = sorted({p for p, kind in product_mentions(data) if kind != POP})
                if mentioned:
                    msgs.append(_msg("lc.shopping", sid, t, kind="mention", product_ids=mentioned))
            elif rec["method"] == ROOM and t - last_room >= ROOM_EVERY_MS:
                last_room = t
                msgs.append(_msg("lc.room", sid, t, viewers=_int(data.get("total")), total_viewers=_int(data.get("totalUser"))))

    msgs = [m for m in msgs if start_ms <= m.t_ms <= end_ms]
    msgs.sort(key=lambda m: m.t_ms)
    session_info = {"channel_code": manifest["channel_code"], "group": manifest["group"],
                    "title": (manifest.get("room") or {}).get("title"), "started_ms": started,
                    "catalog_path": f"{raw}/catalog.json"}
    return ([_msg("lc.session", sid, start_ms, type="start", **session_info)] + msgs
            + [_msg("lc.session", sid, end_ms, type="end", **session_info)])


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
