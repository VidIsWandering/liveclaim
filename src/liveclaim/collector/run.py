"""Collector entry points.

Record one session now:
    uv run python -m liveclaim.collector.run record <username> --group koc --minutes 60

Watch a channel list and record whoever goes live, within the parallel/per-channel limits;
from --until on, start nothing new and exit once running sessions finish:
    uv run python -m liveclaim.collector.run watch private/channels/selected.csv --until 01:00

Day-to-day operation goes through liveclaim.collector.ctl (docs/07-van-hanh-thu-thap.md).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import signal
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from TikTokLive.client.web.web_client import TikTokWebClient
from TikTokLive.client.web.web_settings import WebDefaults

from liveclaim.collector.anonymize import Anonymizer
from liveclaim.collector.channels import GROUPS, load_candidates
from liveclaim.collector.config import CollectorConfig
from liveclaim.collector.postprocess import BUSY_EXIT_CODE, PROCESSED_FILE, is_locked
from liveclaim.collector.products import ProductCatalog
from liveclaim.collector.recorder import SessionRecorder
from liveclaim.collector.registry import ChannelRegistry
from liveclaim.collector.screening import channel_shares, is_off_domain, screen_pending
from liveclaim.collector.tiktok import fetch_room_status

log = logging.getLogger("collector")
UNRECORDABLE_RETRY_S = 1800
LOOKUP_DELAY_S = 1.5
OFFLINE_BACKOFF_MAX_POLLS = 4  # a channel offline for a while is looked up about every 15 min
POSTPROCESS_FAILED = "postprocess.failed"


async def postprocess_in_background(session_dir: Path) -> None:
    """Post-process one finished session in a low-priority subprocess (CPU stays free for recording)."""
    with (session_dir / "postprocess.log").open("a", encoding="utf-8") as out:
        proc = await asyncio.create_subprocess_exec(
            "nice", "-n", "10", sys.executable, "-m", "liveclaim.collector.postprocess", str(session_dir),
            "--threads", "2", stdout=out, stderr=out,
        )
        code = await proc.wait()
    if code == BUSY_EXIT_CODE:
        log.info("post-processing %s is already running elsewhere; skipped", session_dir.name)
    elif code != 0:
        (session_dir / POSTPROCESS_FAILED).write_text(f"exit {code}\n", encoding="utf-8")
        log.error("post-processing %s failed (exit %s), see postprocess.log", session_dir.name, code)
    else:
        log.info("post-processed %s", session_dir.name)


def active_codes(staging_dir: Path, stale_after_s: int = 600) -> set[str]:
    """Channels being recorded right now by any collector process: session folders without a
    manifest that are still being written. Lets two watchers overlap (handover after a code
    update) without recording a channel twice or exceeding the parallel limit."""
    codes = set()
    for d in staging_dir.glob("CH*_*"):
        if not d.is_dir() or (d / "manifest.json").exists():
            continue
        newest = max((f.stat().st_mtime for f in d.iterdir() if f.is_file()), default=0)
        if time.time() - newest < stale_after_s:
            codes.add(d.name.split("_", 1)[0])
    return codes


def next_unprocessed(staging_dir: Path) -> Path | None:
    for manifest in sorted(staging_dir.glob("*/manifest.json")):
        d = manifest.parent
        if not (d / PROCESSED_FILE).exists() and not (d / POSTPROCESS_FAILED).exists() and not is_locked(d):
            return d
    return None


@dataclass(frozen=True)
class Limits:
    max_parallel: int = 6  # 6 used ~6.6 Mbit/s and little CPU on 13/10
    per_channel_total: int = 5
    per_channel_daily: int = 1  # sessions per day that every channel may get
    counted_min_seconds: int = 1200  # shorter sessions do not use up a channel's quota
    per_channel_daily_max: int = 2  # with repeats: only to fill idle slots, for under-recorded groups
    repeat_gap_s: int = 3 * 3600  # a repeat starts at least this long after the channel's last session
    ahead_slots: int = 4  # slots that groups above the average recorded minutes may hold together (2 of 6 kept)
    # Per-group cap on a channel's counted sessions, below per_channel_total: by 17/10 official had 11 of 13
    # channels with 3 sessions, so only official channels short of 3 are still recorded (agreed 17/10).
    group_totals: tuple[tuple[str, int], ...] = (("official", 3),)

    def total_cap(self, group: str) -> int:
        return dict(self.group_totals).get(group, self.per_channel_total)


def ahead_capped(group: str, busy_groups: list[str | None], recorded: Counter, limits: Limits) -> bool:
    """Is `group` more than 10% above the average recorded minutes while such groups already hold
    `ahead_slots` slots (agreed 2026-10-13)? Keeps the other slots for under-recorded groups: on
    12/10 official channels filled 3 of 4 slots and a KOC that went live waited half an hour. The
    cost is a kept slot sitting idle while only over-recorded groups are live; the margin lifts the
    cap once the groups are close to even."""
    average = sum(recorded[g] for g in GROUPS) / len(GROUPS)
    ahead = {g for g in GROUPS if recorded[g] > 1.1 * average}
    return group in ahead and sum(g in ahead for g in busy_groups) >= limits.ahead_slots


def repeat_allowed(group: str, today_count: int, total_count: int, last_start_ms: int | None,
                   recorded: Counter, limits: Limits, now_ms: int) -> bool:
    """May a channel already recorded today get another session (agreed 2026-10-11)? Only up to
    per_channel_daily_max, within the channel's total quota, some hours after its last session,
    and only while its group has fewer recorded minutes than the average group. Repeats are
    tried after every channel not yet recorded today, so they only fill otherwise idle slots."""
    if not limits.per_channel_daily <= today_count < limits.per_channel_daily_max:
        return False
    if total_count >= limits.total_cap(group) or last_start_ms is None:
        return False
    if now_ms - last_start_ms < limits.repeat_gap_s * 1000:
        return False
    average = sum(recorded[g] for g in GROUPS) / len(GROUPS)
    return recorded[group] < average


def next_clock_time(hhmm: str, now: datetime | None = None) -> datetime:
    """The next local time at HH:MM (today if still ahead, else tomorrow)."""
    now = now or datetime.now()
    hour, minute = map(int, hhmm.split(":"))
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return target if target > now else target + timedelta(days=1)


def group_minutes(roots: list[Path]) -> Counter:
    """Recorded minutes per channel group, to give under-represented groups first pick."""
    minutes: Counter = Counter()
    for root in roots:
        for manifest in root.glob("*/manifest.json"):
            try:
                m = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            minutes[m["group"]] += m.get("duration_s", 0) / 60
    return minutes


def recent_viewers(observations: Path, max_age_s: int = 2700, tail_bytes: int = 600_000) -> dict[str, int]:
    """Viewer counts of channels the observer (or a manual check) saw live in the last `max_age_s`,
    so a freshly started watcher can rank live channels before its own lookups."""
    if not observations.exists():
        return {}
    with observations.open("rb") as f:
        start = max(0, f.seek(0, 2) - tail_bytes)
        f.seek(start)
        lines = f.read().decode("utf-8", errors="replace").splitlines()[1 if start else 0:]  # skip a cut line
    now, seen = time.time(), {}
    for line in lines:
        try:
            r = json.loads(line)
            age = now - datetime.fromisoformat(r["observed_at"]).timestamp()
        except (ValueError, KeyError, TypeError):
            continue
        if age <= max_age_s:
            seen[r["username"]] = (r.get("viewers") or 0) if r.get("live") else 0
    return seen


def last_session_start(roots: list[Path], counted_min_seconds: int) -> dict[str, int]:
    """Start time (epoch ms) of each channel's latest counted session."""
    last: dict[str, int] = {}
    for root in roots:
        for manifest in root.glob("*/manifest.json"):
            try:
                m = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if m.get("duration_s", 0) >= counted_min_seconds:
                last[m["channel_code"]] = max(last.get(m["channel_code"], 0), m["started_ms"])
    return last


def session_history(roots: list[Path], counted_min_seconds: int) -> tuple[Counter, Counter]:
    """Count recorded sessions per channel code: (total, today in local time)."""
    total: Counter = Counter()
    today: Counter = Counter()
    today_str = datetime.now().strftime("%Y-%m-%d")
    for root in roots:
        for manifest in root.glob("*/manifest.json"):
            try:
                m = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if m.get("duration_s", 0) < counted_min_seconds:
                continue
            total[m["channel_code"]] += 1
            started_local = datetime.fromtimestamp(m["started_ms"] / 1000).strftime("%Y-%m-%d")
            today[m["channel_code"]] += started_local == today_str
    return total, today


async def watch(cfg: CollectorConfig, selected: Path, limits: Limits, minutes: int, poll_s: int, pilot: bool,
                postprocess: bool = True, until: datetime | None = None) -> None:
    anon = Anonymizer(cfg.anon_salt)
    registry = ChannelRegistry(cfg.channels_dir / "channel_codes.csv")
    catalog = ProductCatalog(cfg.catalog_path)
    off_domain_logged: set[str] = set()
    running: dict[str, tuple[SessionRecorder, asyncio.Task]] = {}
    viewers = recent_viewers(cfg.channels_dir / "observations.jsonl")  # username -> viewers when last seen live
    retry_after: dict[str, float] = {}  # code -> monotonic time; channels found unrecordable
    postprocessing: asyncio.Task | None = None
    pace = 1.0  # multiplier on the delay between status lookups; doubles while TikTok degrades replies
    offline_streak: Counter = Counter()  # code -> consecutive offline lookups
    next_check: dict[str, int] = {}  # code -> poll number before which an offline channel is not looked up
    poll_no = 0
    stopping = asyncio.Event()
    draining = asyncio.Event()  # SIGUSR1: start nothing new, exit once running sessions finish
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stopping.set)
    loop.add_signal_handler(signal.SIGUSR1, draining.set)

    if until is not None:
        log.info("watching until %s, then draining", until.strftime("%Y-%m-%d %H:%M"))
    while not stopping.is_set():
        if until is not None and datetime.now() >= until and not draining.is_set():
            log.info("reached --until; starting nothing new, waiting for %d running session(s)", len(running))
            draining.set()
        candidates = load_candidates(selected)  # re-read so the list can be edited while running
        codes = {c.username: registry.code_for(c.username, c.group) for c in candidates}  # file order
        group_of = {codes[c.username]: c.group for c in candidates}
        for code, (_, task) in list(running.items()):
            if task.done():
                running.pop(code)
                if task.exception():
                    log.error("recorder %s crashed: %r", code, task.exception())
                elif task.result() is None:  # live but not recordable (login wall, no shop cart)
                    retry_after[code] = time.monotonic() + UNRECORDABLE_RETRY_S
        roots = [cfg.staging_dir, cfg.archive_dir]
        try:
            await screen_pending([cfg.staging_dir], catalog)
        except Exception as exc:  # screening is advisory; never stop collecting over it
            log.warning("screening failed: %r", exc)
        # Also while draining, so that sessions ending after --until are ready before the final wrapup.
        if postprocess and (postprocessing is None or postprocessing.done()):
            pending = next_unprocessed(cfg.staging_dir)
            if pending is not None:
                postprocessing = asyncio.create_task(postprocess_in_background(pending))
        if draining.is_set():
            if not running:
                log.info("drained: no session running, exiting")
                break
            await asyncio.wait([t for _, t in running.values()], timeout=10)
            continue
        # Busy before the history: a session another watcher finalizes in between is then still busy.
        # The other way round it was neither busy nor counted today, and was started again (CH68, 13/10).
        busy = active_codes(cfg.staging_dir) | set(running)  # includes other watchers' sessions
        shares = channel_shares(roots, limits.counted_min_seconds)
        total, today = session_history(roots, limits.counted_min_seconds)
        recorded = group_minutes(roots)
        last_start = last_session_start(roots, limits.counted_min_seconds)
        now_ms = int(time.time() * 1000)
        random.shuffle(candidates)
        # Least-recorded group first; within a group, channels last seen live with more viewers first (more
        # comments, usually steadier hosts); ties keep the shuffle. 17/10: 22 live channels for 5 slots.
        candidates.sort(key=lambda c: (recorded[c.group], -viewers.get(c.username, 0)))
        firsts = [c for c in candidates if today[codes[c.username]] < limits.per_channel_daily]
        repeats = [c for c in candidates
                   if repeat_allowed(c.group, today[codes[c.username]], total[codes[c.username]],
                                     last_start.get(codes[c.username]), recorded, limits, now_ms)]
        web = TikTokWebClient()
        poll_no += 1
        tally: Counter = Counter()
        tally["done today"] = len(candidates) - len(firsts) - len(repeats)
        try:
            for c, is_repeat in [(c, False) for c in firsts] + [(c, True) for c in repeats]:
                if stopping.is_set() or draining.is_set() or len(busy) >= limits.max_parallel:
                    tally["not checked (slots full or draining)"] += 1
                    continue
                code = codes[c.username]
                if code in busy:
                    tally["recording"] += 1
                    continue
                if ahead_capped(c.group, [group_of.get(b) for b in busy], recorded, limits):
                    tally["group at slot cap"] += 1
                    continue
                if retry_after.get(code, 0) > time.monotonic() or total[code] >= limits.total_cap(c.group):
                    tally["quota/retry"] += 1
                    continue
                if is_off_domain(shares.get(code, [])):
                    tally["off-domain"] += 1
                    if code not in off_domain_logged:
                        log.info("skipping %s: in-domain product share %s", code, [f"{s:.0%}" for s in shares[code]])
                        off_domain_logged.add(code)
                    continue
                if next_check.get(code, 0) > poll_no:
                    tally["backed off (offline)"] += 1
                    continue
                status = await fetch_room_status(web, c.username)
                # ~1 lookup/s for an hour made TikTok degrade replies (11/10); keep 1.5-2.5 s between lookups.
                await asyncio.sleep(pace * (LOOKUP_DELAY_S + random.random()))
                if not status.live:
                    tally["offline" if status.exists else "lookup failed"] += 1
                    viewers.pop(c.username, None)
                    if status.exists:  # check long-offline channels less often: every 1, 2, 3, then 4 polls
                        offline_streak[code] += 1
                        next_check[code] = poll_no + min(offline_streak[code], OFFLINE_BACKOFF_MAX_POLLS)
                    elif tally["lookup failed"] == 1:
                        log.info("lookup failed for %s: %s", code, status.error or "reply without user data")
                    continue
                offline_streak[code] = 0
                viewers[c.username] = status.viewers or 0
                if not status.variants:  # login wall on this session (it varies per live), or degraded reply
                    tally["live, no stream data"] += 1
                    log.info("%s is live but the API returned no stream data; retry in 30 min", code)
                    retry_after[code] = time.monotonic() + UNRECORDABLE_RETRY_S
                    continue
                tally["started (repeat)" if is_repeat else "started"] += 1
                rec = SessionRecorder(username=c.username, channel_code=code, group=c.group,
                                      staging_dir=cfg.staging_dir, anon=anon, max_seconds=minutes * 60, pilot=pilot)
                running[code] = (rec, asyncio.create_task(rec.run(status), name=code))
                busy.add(code)
                log.info("started %s (%s)%s — %d/%d recording", code, c.group,
                         " as a same-day repeat" if is_repeat else "", len(busy), limits.max_parallel)
        finally:
            await web.close()
        log.info("poll: %s; %d/%d recording", dict(tally), len(busy), limits.max_parallel)
        if tally["lookup failed"] >= 3:
            pace = min(pace * 2, 4.0)
            log.warning("TikTok degraded %d lookups; slowing lookups to x%.0f", tally["lookup failed"], pace)
        elif tally["lookup failed"] == 0 and pace > 1.0:
            pace = max(pace / 2, 1.0)
        # Sleep until the next poll, but wake early when a session ends so its slot is refilled.
        stop_waiters = [asyncio.ensure_future(e.wait()) for e in (stopping, draining)]
        await asyncio.wait([*stop_waiters, *(t for _, t in running.values())], timeout=poll_s,
                           return_when=asyncio.FIRST_COMPLETED)
        for w in stop_waiters:
            w.cancel()

    log.info("stopping %d recorder(s)...", len(running))
    for rec, _ in running.values():
        rec.stop()
    await asyncio.gather(*(t for _, t in running.values()), return_exceptions=True)
    if postprocessing is not None and not postprocessing.done():
        log.info("waiting for background post-processing to finish...")
        await postprocessing


async def record_one(cfg: CollectorConfig, username: str, group: str, minutes: int, pilot: bool) -> None:
    registry = ChannelRegistry(cfg.channels_dir / "channel_codes.csv")
    rec = SessionRecorder(username=username, channel_code=registry.code_for(username, group), group=group,
                          staging_dir=cfg.staging_dir, anon=Anonymizer(cfg.anon_salt),
                          max_seconds=minutes * 60, pilot=pilot)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, rec.stop)
    manifest = await rec.run()
    print(json.dumps(manifest, ensure_ascii=False, indent=1) if manifest else "not recordable right now")


def main() -> None:
    ap = argparse.ArgumentParser(description="LiveClaim TikTok LIVE collector")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="record one session now")
    r.add_argument("username")
    r.add_argument("--group", default="unknown")
    w = sub.add_parser("watch", help="record selected channels whenever they go live")
    w.add_argument("selected", type=Path)
    w.add_argument("--max-parallel", type=int, default=Limits.max_parallel)
    w.add_argument("--per-channel-total", type=int, default=Limits.per_channel_total)
    w.add_argument("--group-total", action="append", metavar="GROUP=N",
                   help="per-group cap on a channel's sessions (default official=3); repeatable")
    w.add_argument("--per-channel-daily", type=int, default=Limits.per_channel_daily)
    w.add_argument("--per-channel-daily-max", type=int, default=Limits.per_channel_daily_max,
                   help="sessions per channel per day including same-day repeats (1 disables repeats)")
    w.add_argument("--repeat-gap-hours", type=float, default=Limits.repeat_gap_s / 3600)
    w.add_argument("--ahead-slots", type=int, default=Limits.ahead_slots,
                   help="slots that groups above the average recorded minutes may hold together")
    w.add_argument("--poll", type=int, default=180, help="seconds between live checks")
    w.add_argument("--no-postprocess", action="store_true", help="do not post-process finished sessions")
    w.add_argument("--until", help="HH:MM local time: start nothing new afterwards, exit when sessions finish")
    for p in (r, w):
        p.add_argument("--minutes", type=int, default=60)
        p.add_argument("--pilot", action="store_true", help="tag sessions as pilot data")
    args = ap.parse_args()

    cfg = CollectorConfig.from_env()
    cfg.staging_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(cfg.staging_dir / "collector.log", encoding="utf-8")],
    )
    for noisy in ("TikTokLive", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if cfg.euler_api_key:
        WebDefaults.tiktok_sign_api_key = cfg.euler_api_key

    if args.cmd == "record":
        asyncio.run(record_one(cfg, args.username.lstrip("@"), args.group, args.minutes, args.pilot))
    else:
        group_totals = tuple((g, int(n)) for g, _, n in (x.partition("=") for x in args.group_total)) \
            if args.group_total else Limits.group_totals
        limits = Limits(args.max_parallel, args.per_channel_total, args.per_channel_daily,
                        per_channel_daily_max=args.per_channel_daily_max,
                        repeat_gap_s=int(args.repeat_gap_hours * 3600), ahead_slots=args.ahead_slots,
                        group_totals=group_totals)
        until = next_clock_time(args.until) if args.until else None
        asyncio.run(watch(cfg, args.selected, limits, args.minutes, args.poll, args.pilot,
                          postprocess=not args.no_postprocess, until=until))


if __name__ == "__main__":
    main()
