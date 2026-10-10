"""Week-1 feasibility probe: connect to a few live rooms, log every event type, sample the stream.

Answers: which event types arrive (comments, live-shopping, captions...), what the stream looks
like (codec, resolution, bitrate), whether the signing server tolerates parallel connections.
Viewer identities are anonymized before anything is written. Output goes to private/probe/.

    uv run python scripts/probe_live.py <username> [<username> ...] --duration 300 --record 120
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from TikTokLive import TikTokLiveClient
from TikTokLive.client.web.web_client import TikTokWebClient

from liveclaim.collector.anonymize import Anonymizer
from liveclaim.collector.events import decode_message
from liveclaim.collector.tiktok import fetch_room_status


class RecordingClient(TikTokLiveClient):
    """TikTokLiveClient that hands every raw webcast message to a sink before dispatch."""

    def __init__(self, *args, sink, **kwargs):
        super().__init__(*args, **kwargs)
        self._sink = sink

    async def _parse_webcast_response_message(self, webcast_response, webcast_response_message):
        if webcast_response_message is not None:
            try:
                self._sink(webcast_response_message.method, webcast_response_message.payload or b"")
            except Exception as exc:  # never let archiving kill the websocket loop
                self._logger.error("sink failed: %r", exc)
        return await super()._parse_webcast_response_message(webcast_response, webcast_response_message)


async def record_stream(url: str, out: Path, seconds: int) -> dict:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-rw_timeout", "15000000", "-i", url, "-t", str(seconds), "-c", "copy", str(out),
    ]
    proc = await asyncio.create_subprocess_exec(*cmd, stderr=asyncio.subprocess.PIPE)
    _, err = await proc.communicate()
    if proc.returncode != 0 or not out.exists():
        return {"error": err.decode()[-500:]}
    probe = await asyncio.create_subprocess_exec(
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(out),
        stdout=asyncio.subprocess.PIPE,
    )
    raw, _ = await probe.communicate()
    info = json.loads(raw)
    fmt = info.get("format", {})
    return {
        "file": out.name,
        "duration_s": float(fmt.get("duration", 0)),
        "size_mb": round(out.stat().st_size / 1e6, 2),
        "bitrate_kbps": round(int(fmt.get("bit_rate", 0)) / 1000),
        "streams": [
            {k: s.get(k) for k in ("codec_type", "codec_name", "width", "height", "r_frame_rate",
                                   "sample_rate", "channels", "bit_rate") if s.get(k) is not None}
            for s in info.get("streams", [])
        ],
    }


async def probe_user(username: str, out_root: Path, duration: int, record: int, anon: Anonymizer) -> dict:
    out = out_root / username
    out.mkdir(parents=True, exist_ok=True)
    web = TikTokWebClient()
    status = await fetch_room_status(web, username)
    summary: dict = {"username": username, "live": status.live, "status": status.to_record()}
    if not status.live:
        await web.close()
        return summary

    try:
        info = await web.fetch_room_info(room_id=int(status.room_id))
        summary["room"] = {
            "has_commerce_goods": info.get("has_commerce_goods"),
            "hashtag": (info.get("hashtag") or {}).get("title"),
            "age_restricted": (info.get("age_restricted") or {}).get("restricted"),
            "drm_type": (info.get("stream_url") or {}).get("drm_type"),
            "user_count": info.get("user_count"),
        }
    except Exception as exc:
        summary["room"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    await web.close()

    counts: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    events_file = (out / "events.jsonl").open("w", encoding="utf-8")

    def sink(method: str, payload: bytes) -> None:
        rec = decode_message(method, payload, anon)
        counts[method if rec["data"] is not None else f"{method}!{rec.get('error', '')[:30]}"] += 1
        sizes[method] += len(payload)
        events_file.write(json.dumps(rec, ensure_ascii=False) + "\n")

    client = RecordingClient(unique_id=f"@{username}", sink=sink)
    tasks = []
    variant = status.best_variant(("hd", "sd", "origin"))
    if record and variant and variant.flv_url:
        tasks.append(record_stream(variant.flv_url, out / f"stream_{variant.quality}.flv", record))
    audio_only = next((v for v in status.variants if v.quality == "ao" and v.flv_url), None)
    if record and audio_only:
        tasks.append(record_stream(audio_only.flv_url, out / "stream_ao.flv", min(record, 60)))
    rec_task = asyncio.gather(*tasks)

    t0 = time.monotonic()
    try:
        await client.start(fetch_live_check=False, room_id=int(status.room_id))
        await asyncio.sleep(duration)
        summary["ws"] = "ok"
    except Exception as exc:
        summary["ws"] = f"{type(exc).__name__}: {exc}"[:400]
    finally:
        try:
            await client.disconnect()
        except Exception as exc:
            print(f"disconnect failed: {exc!r}")
        events_file.close()
    summary["ws_seconds"] = round(time.monotonic() - t0)
    summary["recordings"] = await rec_task
    summary["event_counts"] = dict(counts.most_common())
    summary["event_bytes"] = dict(sizes.most_common())
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("usernames", nargs="+")
    ap.add_argument("--duration", type=int, default=300, help="seconds to stay connected")
    ap.add_argument("--record", type=int, default=120, help="seconds of stream to record (0 = none)")
    ap.add_argument("--out", type=Path, default=Path("private/probe"))
    args = ap.parse_args()
    load_dotenv(".env")
    anon = Anonymizer(os.environ.get("LIVECLAIM_ANON_SALT", ""))
    results = await asyncio.gather(
        *(probe_user(u.lstrip("@"), args.out, args.duration, args.record, anon) for u in args.usernames)
    )
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if k != "status"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
