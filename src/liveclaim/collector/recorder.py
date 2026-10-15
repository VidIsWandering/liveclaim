"""Record one live session: every webcast event plus the raw stream, then write a manifest.

Raw-first by design (docs/quyet-dinh.md): the recorder only archives what TikTok sends;
audio extraction, VAD and keyframes happen later in post-processing.

Layout of a finished session (all names use the channel code, never the account name)::

    <staging>/<CHxx_YYYYmmddTHHMMSSZ>/
        manifest.json     what was recorded, when, checksums, end reason
        room.json         curated room metadata at session start
        events.jsonl.gz   one anonymized record per webcast message (recv_ms = epoch ms)
        video_00.flv ...  stream copy of the pull stream; a new part after each reconnect
        recorder.log
"""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import hashlib
import json
import logging
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from TikTokLive import TikTokLiveClient
from TikTokLive.client.web.web_client import TikTokWebClient
from TikTokLive.events import LiveEndEvent

from liveclaim.collector.anonymize import Anonymizer
from liveclaim.collector.events import decode_message
from liveclaim.collector.media import repair_flv
from liveclaim.collector.tiktok import RoomStatus, fetch_room_status

MANIFEST_SCHEMA = 1
RECORDING_FILE = "recording.json"  # written at start: lets status/recovery know group and deadline
PREFERRED_QUALITIES = ("hd", "sd", "ld", "origin")  # only "hd" (720p) was offered in Oct 2026 probes
ROOM_FIELDS = ("title", "has_commerce_goods", "user_count", "like_count", "start_time", "create_time")
# A stream that arrives slower than real time leaves the video behind the wall clock that events are
# stamped with (14/10: up to 2 min after an hour). Past this lag the part is ended and the stream
# reopened at the live edge; each part is anchored at its wall-clock start, so alignment is restored.
LAG_RESYNC_S = 20.0


class ArchivingClient(TikTokLiveClient):
    """TikTokLiveClient that archives every raw webcast message before normal dispatch."""

    def __init__(self, *args, sink, **kwargs):
        super().__init__(*args, **kwargs)
        self._sink = sink

    async def _parse_webcast_response_message(self, webcast_response, webcast_response_message):
        if webcast_response_message is not None:
            try:
                self._sink(webcast_response_message.method, webcast_response_message.payload or b"")
            except Exception:  # archiving must never kill the websocket loop
                self._logger.exception("event sink failed")
        return await super()._parse_webcast_response_message(webcast_response, webcast_response_message)


@dataclass
class VideoPart:
    file: str
    started_ms: int
    ended_ms: int | None = None
    exit_code: int | None = None
    lag_resync_s: float | None = None  # set when the part was ended because the video fell behind


WALL_SLICE_S = 15.0


async def wait_wall(aws: list, deadline: float) -> None:
    """Wait until one of `aws` is done or the wall clock reaches `deadline` (epoch seconds). asyncio's
    timers run on time.monotonic(), which in WSL2 runs slow against the wall clock (2.4% on 10/10,
    10.6% over 30 s on 15/10): one timeout of an hour fired 1-2 min late, so the websocket stayed open
    past the session's end. Short slices re-read the wall clock."""
    while (left := deadline - time.time()) > 0:
        done, _ = await asyncio.wait(aws, timeout=min(left, WALL_SLICE_S), return_when=asyncio.FIRST_COMPLETED)
        if done:
            return


async def bounded(aw, seconds: float) -> bool:
    """Await `aw` for at most `seconds`; True if it finished (its exception is raised). Past the limit it
    is cancelled and False returned at once: asyncio.wait_for would also wait for the cancelled call to
    unwind, which is how sessions on 14/10 were finalized up to 2 min after their deadline."""
    fut = asyncio.ensure_future(aw)
    done, _ = await asyncio.wait({fut}, timeout=seconds)
    if fut in done:
        if not fut.cancelled() and fut.exception() is not None:
            raise fut.exception()
        return True
    fut.cancel()
    fut.add_done_callback(lambda f: f.cancelled() or f.exception())  # retrieved: no "never retrieved" warning
    return False


async def watch_progress(proc: asyncio.subprocess.Process, part: VideoPart, log: logging.Logger,
                         limit_s: float = LAG_RESYNC_S) -> None:
    """Drain ffmpeg's `-progress pipe:1` output (an undrained pipe would stall ffmpeg) and terminate
    the process once the copied media is more than `limit_s` behind the wall clock since the part
    started."""
    async for raw in proc.stdout:
        key, _, value = raw.decode(errors="replace").strip().partition("=")
        if key != "out_time_us" or part.lag_resync_s is not None:
            continue
        try:
            media_s = int(value) / 1e6
        except ValueError:  # N/A before the first packet
            continue
        lag = time.time() - part.started_ms / 1000 - media_s
        if lag > limit_s:
            part.lag_resync_s = round(lag, 1)
            log.info("video part %s is %.0f s behind the live stream; reopening it", part.file, lag)
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()


@dataclass
class SessionState:
    session_id: str
    started_ms: int
    deadline: float  # epoch seconds. Wall clock on purpose: in WSL2 time.monotonic() runs slow (see wait_wall)
    stop_requested: asyncio.Event
    live_ended: asyncio.Event = field(default_factory=asyncio.Event)
    event_counts: Counter = field(default_factory=Counter)
    video_parts: list[VideoPart] = field(default_factory=list)
    ws_connects: int = 0
    errors: list[str] = field(default_factory=list)

    def remaining(self) -> float:
        return self.deadline - time.time()

    def done(self) -> bool:
        return self.remaining() <= 0 or self.live_ended.is_set() or self.stop_requested.is_set()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).isoformat(timespec="milliseconds")


async def _ffprobe(path: Path) -> dict[str, Any]:
    proc = await asyncio.create_subprocess_exec(
        "ffprobe", "-v", "error", "-show_entries", "format=duration,bit_rate", "-of", "json", str(path),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )
    out, _ = await proc.communicate()
    fmt = json.loads(out or b"{}").get("format", {})
    return {"duration_s": round(float(fmt.get("duration", 0) or 0), 2), "bitrate_bps": int(fmt.get("bit_rate", 0) or 0)}


class SessionRecorder:
    def __init__(
        self,
        *,
        username: str,
        channel_code: str,
        group: str,
        staging_dir: Path,
        anon: Anonymizer,
        max_seconds: int = 3600,
        pilot: bool = False,
        require_shop: bool = True,
    ):
        self.username = username
        self.channel_code = channel_code
        self.group = group
        self.staging_dir = staging_dir
        self.anon = anon
        self.max_seconds = max_seconds
        self.pilot = pilot
        self.require_shop = require_shop
        self.state: SessionState | None = None
        self._stop = asyncio.Event()  # set by stop(), possibly before the session state exists
        self.log = logging.getLogger(f"recorder.{channel_code}")

    def stop(self) -> None:
        """Ask the recording to finish early (it still finalizes its manifest); safe at any time."""
        self._stop.set()

    async def run(self, status: RoomStatus | None = None) -> dict[str, Any] | None:
        """Record until the time limit, the end of the live, or stop(). Returns the manifest."""
        web = TikTokWebClient()
        try:
            status = status or await fetch_room_status(web, self.username)
            variant = status.best_variant(PREFERRED_QUALITIES) if status.live else None
            if variant is None:
                self.log.info("not recordable: live=%s variants=%d", status.live, len(status.variants))
                return None
            room = await self._room_metadata(web, int(status.room_id))
        finally:
            await web.close()
        if self._stop.is_set():
            return None
        if room.get("age_restricted"):
            self.log.info("skipped: room requires login (age restricted)")
            return None
        if self.require_shop and room.get("has_commerce_goods") is False:
            self.log.info("skipped: no TikTok Shop cart in this live")
            return None

        now_ms = int(time.time() * 1000)
        session_id = f"{self.channel_code}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
        out = self.staging_dir / session_id
        out.mkdir(parents=True, exist_ok=False)
        handler = logging.FileHandler(out / "recorder.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.log.addHandler(handler)
        self.state = SessionState(session_id, now_ms, now_ms / 1000 + self.max_seconds, stop_requested=self._stop)
        (out / "room.json").write_text(json.dumps(room, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / RECORDING_FILE).write_text(json.dumps({
            "session_id": session_id, "channel_code": self.channel_code, "group": self.group,
            "pilot": self.pilot, "started_ms": now_ms, "deadline_ms": int(self.state.deadline * 1000),
            "live_started_at": _utc(status.started_at * 1000) if status.started_at else None,
            "stream": {"quality": variant.quality, "resolution": variant.resolution,
                       "advertised_bitrate_bps": variant.bitrate_bps, "vcodec": variant.vcodec},
        }, indent=1), encoding="utf-8")
        self.log.info("recording %s (%s %s, %s)", session_id, variant.quality, variant.resolution, status.title)

        try:
            with (out / "events.jsonl").open("w", encoding="utf-8", buffering=1) as events:
                await asyncio.gather(
                    self._record_events(int(status.room_id), events),
                    self._record_video(out, variant.flv_url),
                )
        finally:
            manifest = await self._finalize(out, status, variant, room)
            self.log.removeHandler(handler)
            handler.close()
        return manifest

    async def _room_metadata(self, web: TikTokWebClient, room_id: int) -> dict[str, Any]:
        try:
            info = await web.fetch_room_info(room_id=room_id)
        except Exception as exc:  # AgeRestrictedError and friends
            return {"room_id": str(room_id), "age_restricted": "AgeRestricted" in type(exc).__name__,
                    "error": f"{type(exc).__name__}: {exc}"[:200]}
        meta = {k: info.get(k) for k in ROOM_FIELDS}
        meta.update(
            room_id=str(room_id),
            hashtag=(info.get("hashtag") or {}).get("title"),
            age_restricted=bool((info.get("age_restricted") or {}).get("restricted")),
            stream_resolution=(info.get("stream_url") or {}).get("default_resolution"),
        )
        return meta

    async def _record_events(self, room_id: int, events_file) -> None:
        st = self.state

        def sink(method: str, payload: bytes) -> None:
            if events_file.closed:  # a websocket left to unwind in the background after the session ended
                return
            rec = decode_message(method, payload, self.anon)
            st.event_counts[method] += 1
            events_file.write(json.dumps(rec, ensure_ascii=False) + "\n")

        backoff = 2.0
        while not st.done():
            client = ArchivingClient(unique_id=f"@{self.username}", sink=sink)
            client.on(LiveEndEvent)(lambda _e: st.live_ended.set())
            task = None
            try:
                task = await client.start(fetch_live_check=False, room_id=room_id)
                st.ws_connects += 1
                backoff = 2.0
                stop_waiters = [asyncio.ensure_future(e.wait()) for e in (st.live_ended, st.stop_requested)]
                await wait_wall([task, *stop_waiters], st.deadline)
                for w in stop_waiters:
                    w.cancel()
            except Exception as exc:
                st.errors.append(f"ws: {type(exc).__name__}: {exc}"[:300])
                self.log.warning("websocket error: %s", exc)
            finally:
                await self._close_client(client, task)
            if not st.done():
                self.log.info("websocket closed early; reconnecting in %.0fs", backoff)
                await self._sleep_unless_done(backoff)
                backoff = min(backoff * 2, 60)

    async def _close_client(self, client: ArchivingClient, task: asyncio.Task | None) -> None:
        """Disconnect, but never hang: TikTokLive's disconnect() waits forever on its websocket task
        when called while the connection is still being established. Each step waits a bounded time
        and an overrunning step is left to unwind in the background (see `bounded`)."""
        started = time.monotonic()
        try:
            # Not close_client=True: TikTokLiveClient.close() calls run_until_complete() on the running
            # loop, which would cancel every task in it (all other recordings) if it did not raise.
            if not await bounded(client.disconnect(), 10):
                self.log.warning("websocket disconnect took over 10 s; left to finish in the background")
        except Exception as exc:
            self.log.warning("websocket did not close cleanly (%r)", exc)
        if task is not None and not task.done():
            task.cancel()
            if not await bounded(task, 5):
                self.log.warning("websocket task still unwinding after 5 s; left in the background")
        with contextlib.suppress(Exception):
            await bounded(client.web.close(), 5)
        if time.monotonic() - started > 20:
            self.log.warning("closing the websocket took %.0f s", time.monotonic() - started)

    async def _record_video(self, out: Path, flv_url: str | None) -> None:
        st = self.state
        backoff = 2.0
        url = flv_url
        while not st.done():
            part = VideoPart(file=f"video_{len(st.video_parts):02d}.flv", started_ms=int(time.time() * 1000))
            st.video_parts.append(part)
            cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "warning", "-y",
                   "-progress", "pipe:1", "-stats_period", "5",
                   "-rw_timeout", "20000000", "-i", url, "-t", f"{max(st.remaining(), 1):.0f}",
                   "-c", "copy", "-f", "flv", str(out / part.file)]
            with (out / "ffmpeg.log").open("a", encoding="utf-8") as ff_log:
                ff_log.write(f"--- {part.file} {_utc(part.started_ms)}\n")
                ff_log.flush()
                proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=ff_log)
                progress = asyncio.ensure_future(watch_progress(proc, part, self.log))
                stop_waiters = [asyncio.ensure_future(e.wait()) for e in (st.live_ended, st.stop_requested)]
                proc_wait = asyncio.ensure_future(proc.wait())
                # -t counts media time, so a lagging stream would run past the deadline: also stop on the wall clock.
                await wait_wall([proc_wait, *stop_waiters], st.deadline + 5)
                for w in stop_waiters:
                    w.cancel()
                if proc.returncode is None:  # stop requested or deadline: let ffmpeg close the file cleanly
                    proc.terminate()
                    try:  # longer than -rw_timeout: ffmpeg may be blocked on a dead network read
                        await asyncio.wait_for(proc.wait(), 30)
                    except TimeoutError:
                        proc.kill()
                        await proc.wait()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(progress, 5)  # ends at EOF of ffmpeg's stdout
            part.ended_ms, part.exit_code = int(time.time() * 1000), proc.returncode
            # ffmpeg's -t counts media time, which can run slightly ahead of the wall clock.
            if st.done() or st.remaining() < 15:
                break
            # Stream dropped or fell behind before the deadline: is the live still on? Refresh the signed URL.
            if part.lag_resync_s is None:
                self.log.info("video part %s ended early (exit %s)", part.file, proc.returncode)
            web = TikTokWebClient()
            try:
                status = await fetch_room_status(web, self.username)
            finally:
                await web.close()
            variant = status.best_variant(PREFERRED_QUALITIES) if status.live else None
            if variant is None:
                self.log.info("room no longer live; ending session")
                st.live_ended.set()
                break
            url = variant.flv_url
            await self._sleep_unless_done(backoff)
            backoff = min(backoff * 2, 60)

    async def _sleep_unless_done(self, seconds: float) -> None:
        st = self.state
        try:
            await asyncio.wait_for(st.stop_requested.wait(), timeout=min(seconds, max(st.remaining(), 0)))
        except TimeoutError:
            pass

    async def _finalize(self, out: Path, status: RoomStatus, variant, room: dict) -> dict[str, Any]:
        st = self.state
        ended_ms = int(time.time() * 1000)
        raw = out / "events.jsonl"
        gz = out / "events.jsonl.gz"
        if raw.exists():
            with raw.open("rb") as src, gzip.open(gz, "wb", compresslevel=6) as dst:
                shutil.copyfileobj(src, dst)
            raw.unlink()

        parts = []
        for p in st.video_parts:
            path = out / p.file
            if not path.exists() or path.stat().st_size == 0:
                path.unlink(missing_ok=True)
                continue
            if p.exit_code != 0:  # killed or failed: the FLV header may still carry the planned duration
                await asyncio.to_thread(repair_flv, path)
            parts.append({**p.__dict__, **(await _ffprobe(path)), "size": path.stat().st_size, "sha256": _sha256(path)})

        if st.stop_requested.is_set():
            end_reason = "stopped"
        elif st.live_ended.is_set():
            end_reason = "live_ended"
        else:
            end_reason = "time_limit"
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "session_id": st.session_id,
            "channel_code": self.channel_code,
            "group": self.group,
            "pilot": self.pilot,
            "started_at": _utc(st.started_ms),
            "ended_at": _utc(ended_ms),
            "started_ms": st.started_ms,
            "duration_s": round((ended_ms - st.started_ms) / 1000, 1),
            "end_reason": end_reason,
            "live_started_at": _utc(status.started_at * 1000) if status.started_at else None,
            "room": room,
            "stream": {"quality": variant.quality, "resolution": variant.resolution,
                       "advertised_bitrate_bps": variant.bitrate_bps, "vcodec": variant.vcodec},
            "video_parts": parts,
            "events": {"file": gz.name, "count": sum(st.event_counts.values()),
                       "by_method": dict(st.event_counts.most_common()), "ws_connects": st.ws_connects,
                       "size": gz.stat().st_size if gz.exists() else 0,
                       "sha256": _sha256(gz) if gz.exists() else None},
            "errors": st.errors[-20:],
            "tool_versions": {"liveclaim": version("liveclaim"), "TikTokLive": version("TikTokLive")},
        }
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        self.log.info("finalized %s: %s, %.0fs, %d events, %d video parts",
                      st.session_id, end_reason, manifest["duration_s"], manifest["events"]["count"], len(parts))
        return manifest
