"""Poll candidate channels and log who is live, to pick channels from data rather than guesses.

Each poll appends one JSON line per channel to the observations file, so running it every
few minutes for a week yields live frequency, typical hours and stream quality per channel.

    uv run python -m liveclaim.collector.observe private/channels/candidates.csv \
        --out private/channels/observations.jsonl [--interval 600]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

from TikTokLive.client.web.web_client import TikTokWebClient

from liveclaim.collector.channels import Candidate, load_candidates
from liveclaim.collector.run import next_clock_time
from liveclaim.collector.tiktok import RoomStatus, fetch_room_status


async def poll_once(candidates: list[Candidate], delay_s: float) -> list[RoomStatus]:
    web = TikTokWebClient()
    statuses = []
    try:
        for c in candidates:
            statuses.append(await fetch_room_status(web, c.username))
            await asyncio.sleep(delay_s + random.uniform(0, delay_s / 2))
    finally:
        await web.close()
    return statuses


def append_observations(path: Path, candidates: list[Candidate], statuses: list[RoomStatus]) -> None:
    observed_at = datetime.now(UTC).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for c, s in zip(candidates, statuses):
            rec = {"observed_at": observed_at, "group": c.group, **s.to_record()}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def print_table(candidates: list[Candidate], statuses: list[RoomStatus]) -> None:
    print(f"{'username':<26}{'group':<9}{'state':<10}{'followers':>10}{'viewers':>8}  streams / title")
    for c, s in zip(candidates, statuses):
        state = "LIVE" if s.live else ("offline" if s.exists else (s.error or "missing")[:9])
        streams = ",".join(
            f"{v.quality}:{v.resolution or '?'}@{(v.bitrate_bps or 0) // 1000}k" for v in s.variants
        )
        title = (s.title or "")[:40]
        followers = f"{s.followers:,}" if s.followers is not None else "-"
        viewers = s.viewers if s.live and s.viewers is not None else "-"
        print(f"{c.username:<26}{c.group:<9}{state:<10}{followers:>10}{viewers:>8}  {streams} {title}")
    live = sum(s.live for s in statuses)
    missing = sum(not s.exists for s in statuses)
    print(f"\n{len(statuses)} checked: {live} live, {missing} missing/error")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("candidates", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--interval", type=int, default=0, help="seconds between polls; 0 = poll once")
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    ap.add_argument("--until", help="HH:MM local time to stop polling")
    ap.add_argument("--start-delay", type=int, default=0, help="seconds to wait before the first poll")
    args = ap.parse_args()
    until = next_clock_time(args.until) if args.until else None
    await asyncio.sleep(args.start_delay)  # do not add a burst of lookups on top of a starting watcher

    while True:
        candidates = load_candidates(args.candidates)  # re-read so new candidates are picked up
        started = time.monotonic()
        statuses = await poll_once(candidates, args.delay)
        append_observations(args.out, candidates, statuses)
        print(f"== {datetime.now().isoformat(timespec='seconds')}")
        print_table(candidates, statuses)
        if not args.interval or (until is not None and datetime.now() >= until):
            break
        await asyncio.sleep(max(0.0, args.interval - (time.monotonic() - started)))


if __name__ == "__main__":
    asyncio.run(main())
