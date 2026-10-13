"""Operate an evening collection run (docs/07-van-hanh-thu-thap.md).

    uv run python -m liveclaim.collector.ctl start [--until 01:00] [--max-parallel 6] [--ahead-slots 4] [--pilot]
    uv run python -m liveclaim.collector.ctl status
    uv run python -m liveclaim.collector.ctl stop [--now | --within MINUTES]
    uv run python -m liveclaim.collector.ctl wrapup [--keep-raw]
    uv run python -m liveclaim.collector.ctl events      # event stream for Claude Code's Monitor

start: pre-flight checks, then the watcher and the live-status observer, detached (closing the
terminal or VS Code does not stop them). stop: no new sessions; running ones finish (default),
end now (--now), or finish if they can within MINUTES and are cut then (--within).
wrapup: recovers interrupted sessions, post-processes and screens finished ones, archives them
to D: and, once a session is verified and archived, deletes its staging copy incl. the raw
720p video (approved by the user 2026-10-10; --keep-raw to skip).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from liveclaim.collector.archive import (
    ARCHIVED_FILE,
    archive_session,
    repair_killed_parts,
    verify_processed,
)
from liveclaim.collector.audit import audit_session
from liveclaim.collector.channels import load_candidates
from liveclaim.collector.config import CollectorConfig
from liveclaim.collector.postprocess import PROCESSED_FILE, SessionBusy, process_session
from liveclaim.collector.products import ProductCatalog
from liveclaim.collector.recorder import RECORDING_FILE
from liveclaim.collector.recovery import recover_interrupted
from liveclaim.collector.registry import ChannelRegistry
from liveclaim.collector.run import (
    Limits,
    group_minutes,
    last_session_start,
    repeat_allowed,
    session_history,
)
from liveclaim.collector.screening import SCREENING_FILE, screen_pending

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SELECTED = Path("private/channels/selected.csv")
CANDIDATES = Path("private/channels/candidates.csv")
OBSERVATIONS = Path("private/channels/observations.jsonl")
DEFAULT_SESSION_MIN = 60
COUNTED_MIN = 20  # sessions shorter than this do not use up a channel's quota (run.Limits)
STALE_AFTER_S = 600  # an unfinished session untouched this long, past its deadline, was interrupted
MIN_FREE_GB = {"/mnt/c": 15, "/mnt/d": 10}  # C: holds the WSL virtual disk with staging data
WARN_FREE_GB = {"/mnt/c": 30, "/mnt/d": 25}


def _staging_of(pid: int) -> Path | None:
    """The staging dir a collector process works on (its LIVECLAIM_STAGING_DIR, resolved from its cwd)."""
    try:
        env = dict(kv.split("=", 1) for kv in (Path(f"/proc/{pid}") / "environ").read_bytes().decode(
            errors="replace").split("\0") if "=" in kv)
        cwd = Path(os.readlink(f"/proc/{pid}/cwd"))
    except OSError:
        return None
    return (cwd / env.get("LIVECLAIM_STAGING_DIR", "data/staging")).resolve()


def find_processes(module: str, subcommand: str | None = None,
                   staging_dir: Path | None = None) -> list[tuple[int, list[str]]]:
    """Python processes running ``-m <module> [subcommand]`` (wrappers such as timeout excluded),
    limited to those working on ``staging_dir`` (default: this configuration's)."""
    staging = (staging_dir or CollectorConfig.from_env().staging_dir).resolve()
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            argv = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if "python" not in Path(argv[0]).name or module not in argv:
            continue
        if (subcommand is None or subcommand in argv) and _staging_of(int(proc.name)) == staging:
            found.append((int(proc.name), argv))
    return found


def arg_value(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def disk_report() -> list[tuple[str, float, str]]:
    rows = []
    for mount, min_free in MIN_FREE_GB.items():
        free = shutil.disk_usage(mount).free / 1e9
        level = "LOW" if free < min_free else "warn" if free < WARN_FREE_GB[mount] else "ok"
        rows.append((mount, free, level))
    return rows


def load_manifest(session_dir: Path) -> dict | None:
    try:
        return json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def all_sessions(cfg: CollectorConfig) -> dict[str, Path]:
    """session_id -> folder; the staging copy wins while both exist."""
    found: dict[str, Path] = {}
    for root in (cfg.archive_dir, cfg.staging_dir):
        if root.exists():
            for m in root.glob("*/manifest.json"):
                found[m.parent.name] = m.parent
    return found


def active_recordings(cfg: CollectorConfig) -> list[Path]:
    return sorted(d for d in cfg.staging_dir.glob("CH*_*") if d.is_dir() and not (d / "manifest.json").exists())


def recording_times(d: Path) -> tuple[float, float, str]:
    """(elapsed_min, remaining_min, group) of an unfinished session."""
    info = json.loads((d / RECORDING_FILE).read_text()) if (d / RECORDING_FILE).exists() else {}
    started = info.get("started_ms", 0) / 1000 or datetime.strptime(
        d.name.split("_", 1)[1], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC).timestamp()
    deadline = info.get("deadline_ms", 0) / 1000 or started + DEFAULT_SESSION_MIN * 60
    now = time.time()
    return (now - started) / 60, (deadline - now) / 60, info.get("group", "?")


def is_stale(d: Path) -> bool:
    newest = max((p.stat().st_mtime for p in d.rglob("*") if p.is_file()), default=0)
    _, remaining, _ = recording_times(d)
    return remaining * 60 < -STALE_AFTER_S and time.time() - newest > STALE_AFTER_S


def last_observation(path: Path = OBSERVATIONS, tail_bytes: int = 400_000) -> tuple[str | None, list[dict]]:
    """Records of the most recent observer poll (read from the end of the file)."""
    if not path.exists():
        return None, []
    with path.open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - tail_bytes))
        lines = f.read().decode("utf-8", errors="replace").splitlines()[1:]
    records = [json.loads(x) for x in lines if x.strip().startswith("{")]
    if not records:
        return None, []
    last = max(r["observed_at"] for r in records)
    return last, [r for r in records if r["observed_at"] == last]


def live_now_line(cfg: CollectorConfig) -> str:
    """Summarize which selected channels were live at the last observer poll, and how many can still
    be recorded today (not recorded yet, not in progress)."""
    when, records = last_observation()
    if when is None:
        return "live now: no observations yet"
    selected = {c.username: c.group for c in load_candidates(SELECTED)}
    registry = ChannelRegistry(cfg.channels_dir / "channel_codes.csv")
    roots = [cfg.staging_dir, cfg.archive_dir]
    total, today = session_history(roots, COUNTED_MIN * 60)
    recorded, last_start = group_minutes(roots), last_session_start(roots, COUNTED_MIN * 60)
    limits, now_ms = Limits(), int(time.time() * 1000)
    recording = {d.name.split("_", 1)[0] for d in active_recordings(cfg)}
    live, open_, repeat = Counter(), Counter(), Counter()
    for r in records:
        group = selected.get(r["username"])
        if group is None or not r.get("live") or not r.get("variants"):
            continue
        live[group] += 1
        code = registry.code_for(r["username"], group)
        if code not in recording and today[code] == 0:
            open_[group] += 1
        elif code not in recording and repeat_allowed(group, today[code], total[code], last_start.get(code),
                                                      recorded, limits, now_ms):
            repeat[group] += 1
    local = datetime.fromisoformat(when).astimezone().strftime("%H:%M")
    groups = "  ".join(f"{g}: {live[g]} live / {open_[g]} new / {repeat[g]} repeatable"
                       for g in ("koc", "official", "seller"))
    return f"live now (observer {local}): {sum(live.values())} selected channels live — {groups}"


def session_row(d: Path, m: dict) -> str:
    screening = json.loads((d / SCREENING_FILE).read_text()) if (d / SCREENING_FILE).exists() else {}
    share = screening.get("in_domain_share")
    flags = "".join([
        "P" if (d / PROCESSED_FILE).exists() else "-",
        "A" if (d / ARCHIVED_FILE).exists() else "-",
    ])
    started = datetime.fromtimestamp(m["started_ms"] / 1000).strftime("%m-%d %H:%M")
    return (f"  {m['session_id']:<24}{m['group']:<9}{started:>12}{m['duration_s'] / 60:>6.0f}m "
            f"{m['end_reason']:<11}{m['events']['by_method'].get('WebcastChatMessage', 0):>6}"
            f"{(f'{share:.0%}' if share is not None else '-'):>7}  {flags}{'  pilot' if m.get('pilot') else ''}")


def cmd_status(cfg: CollectorConfig) -> None:
    now = datetime.now()
    print(f"== LiveClaim collection status, {now:%Y-%m-%d %H:%M}")
    for name, procs in (("watcher", find_processes("liveclaim.collector.run", "watch")),
                        ("observer", find_processes("liveclaim.collector.observe"))):
        if procs:
            for pid, argv in procs:
                until = arg_value(argv, "--until") or "(no --until)"
                started = datetime.fromtimestamp(Path(f"/proc/{pid}").stat().st_mtime)
                print(f"{name:<9} running  pid {pid}, since {started:%H:%M}, until {until}")
        else:
            print(f"{name:<9} not running")

    active = active_recordings(cfg)
    watcher_up = bool(find_processes("liveclaim.collector.run", "watch"))
    print(live_now_line(cfg))
    print(f"\nrecording now: {len(active)}")
    for d in active:
        elapsed, remaining, group = recording_times(d)
        size = sum(p.stat().st_size for p in d.glob("*") if p.is_file()) / 1e6
        events = sum(1 for _ in (d / "events.jsonl").open("rb")) if (d / "events.jsonl").exists() else 0
        state = "INTERRUPTED (wrapup recovers it)" if not watcher_up or is_stale(d) else \
            f"ends by {datetime.fromtimestamp(time.time() + remaining * 60):%H:%M} at the latest"
        print(f"  {d.name:<24}{group:<9}{elapsed:>4.0f} min done, {max(remaining, 0):>3.0f} left  "
              f"{size:>5.0f} MB {events:>6} events  {state}")

    sessions = all_sessions(cfg)
    manifests = {sid: m for sid, d in sessions.items() if (m := load_manifest(d))}
    recent = sorted((m["started_ms"], sid) for sid, m in manifests.items()
                    if time.time() * 1000 - m["started_ms"] < 18 * 3600 * 1000)
    print(f"\nfinished in the last 18 h: {len(recent)}   (flags: P post-processed, A archived)")
    print(f"  {'session':<24}{'group':<9}{'started':>12}{'len':>7} {'end':<11}{'cmts':>6}{'domain':>7}")
    for _, sid in recent:
        print(session_row(sessions[sid], manifests[sid]))

    hours, count = Counter(), Counter()
    for m in manifests.values():
        hours[m["group"]] += m["duration_s"] / 3600
        count[m["group"]] += 1
    total_h = sum(hours.values())
    print(f"\ntotal: {len(manifests)} sessions, {total_h:.1f} h  "
          + "  ".join(f"{g}: {count[g]} / {hours[g]:.1f} h" for g in sorted(hours)))

    backlog = [d for d in cfg.staging_dir.glob("*/manifest.json") if not (d.parent / ARCHIVED_FILE).exists()]
    staging_gb = sum(p.stat().st_size for p in cfg.staging_dir.rglob("*") if p.is_file()) / 1e9
    print(f"staging: {staging_gb:.1f} GB, {len(backlog)} finished session(s) not archived yet")
    for mount, free, level in disk_report():
        print(f"disk {mount}: {free:.0f} GB free  [{level}]")

    log_path = cfg.staging_dir / "collector.log"
    if log_path.exists():
        since = datetime.fromtimestamp(time.time() - 6 * 3600).strftime("%Y-%m-%d %H:%M:%S")
        lines = [ln for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-4000:]
                 if (" WARNING " in ln or " ERROR " in ln) and "httpx" not in ln and ln[:19] >= since]
        if lines:
            print("\nwarnings/errors in the last 6 h:")
            for ln in lines[-5:]:
                print(f"  {ln[:160]}")


def cmd_start(cfg: CollectorConfig, until: str, pilot: bool, max_parallel: int = Limits.max_parallel,
              handover: bool = False, ahead_slots: int = Limits.ahead_slots) -> None:
    if find_processes("liveclaim.collector.run", "watch") and not handover:
        sys.exit("a watcher is already running; see `ctl status` (use --handover after `ctl stop` to overlap)")
    for mount, free, level in disk_report():
        print(f"disk {mount}: {free:.0f} GB free [{level}]")
        if level == "LOW":
            sys.exit(f"not starting: too little space on {mount}; run `ctl wrapup` first")
    backlog = [d for d in cfg.staging_dir.glob("*/manifest.json") if not (d.parent / ARCHIVED_FILE).exists()]
    if backlog:
        print(f"note: {len(backlog)} finished session(s) in staging are not archived yet")
    groups = Counter(c.group for c in load_candidates(SELECTED))
    print(f"channels to watch: {sum(groups.values())} " + str(dict(groups)))

    cfg.staging_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    watch_cmd = [py, "-m", "liveclaim.collector.run", "watch", str(SELECTED), "--until", until,
                 "--max-parallel", str(max_parallel), "--ahead-slots", str(ahead_slots)]
    watch_cmd += ["--pilot"] if pilot else []
    # Hourly and slow: the observer only learns live schedules; TikTok degrades replies under load
    # (13/10: a pass at 3 s per lookup during a watcher poll failed 14 of the watcher's lookups).
    observe_cmd = [py, "-m", "liveclaim.collector.observe", str(CANDIDATES), "--out", str(OBSERVATIONS),
                   "--interval", "3600", "--delay", "6", "--start-delay", "900", "--until", until]
    for name, cmd in (("watch", watch_cmd), ("observe", observe_cmd)):
        if name == "observe" and find_processes("liveclaim.collector.observe"):
            print("observer already running; kept")
            continue
        out = (cfg.staging_dir / f"{name}.out").open("a", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
        (cfg.staging_dir / f"{name}.pid").write_text(f"{proc.pid}\n")
        print(f"started {name:<8} pid {proc.pid}")
    print(f"up to {max_parallel} sessions at a time; new sessions start until {until}, "
          "running ones then finish on their own (up to ~60 min)")


def stop_plan(cfg: CollectorConfig, within_min: float | None) -> None:
    """Say what happens to each running session under the chosen way of stopping."""
    for d in active_recordings(cfg):
        elapsed, remaining, group = recording_times(d)
        if within_min is None or remaining <= within_min:
            end_at = elapsed + max(remaining, 0)
            verdict = f"finishes normally by {datetime.fromtimestamp(time.time() + max(remaining, 0) * 60):%H:%M}"
        else:
            end_at = elapsed + within_min
            verdict = f"cut at {datetime.fromtimestamp(time.time() + within_min * 60):%H:%M}"
        kept = "full session" if end_at >= COUNTED_MIN else f"short session (<{COUNTED_MIN} min, kept, not counted)"
        print(f"  {d.name} ({group}): {verdict}, about {end_at:.0f} min recorded -> {kept}")


def cmd_stop(cfg: CollectorConfig, now: bool, within: float | None) -> None:
    watchers = find_processes("liveclaim.collector.run", "watch")
    if not watchers:
        print("no watcher running")
    stop_plan(cfg, 0 if now else within)
    for pid, _ in watchers:
        os.kill(pid, signal.SIGTERM if now else signal.SIGUSR1)
        print(f"watcher {pid}: " + ("stopping now; running sessions end and are finalized within ~20 s"
                                    if now else "no new sessions from now on"))
    if watchers and within is not None and not now:
        subprocess.Popen([sys.executable, "-m", "liveclaim.collector.ctl", "kill-after", str(within)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                         start_new_session=True)
        print(f"sessions still running in {within:g} min will be ended then")
    for pid, _ in find_processes("liveclaim.collector.observe"):
        os.kill(pid, signal.SIGTERM)
        print(f"observer {pid}: stopped")


DEDUP_S = 300
EVENT_LINE = re.compile(
    r"post-processed|post-processing .* failed|WARNING|ERROR|crashed|Traceback|skipping|drained|reached --until"
)


def cmd_events(cfg: CollectorConfig, check_every_s: int = 60) -> None:
    """Print one line per event worth acting on, for Claude Code's Monitor: a session finished
    post-processing (time to audit it), warnings/errors, a channel screened out, draining, the
    watcher no longer running, low disk. Silence means the run is quietly working."""
    log_path = cfg.staging_dir / "collector.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.touch()
    f = log_path.open("r", encoding="utf-8", errors="replace")
    f.seek(0, 2)
    next_check, watcher_reported, disk_reported = 0.0, False, set()
    last_seen: dict[str, float] = {}  # message without timestamp -> last time it was printed
    suppressed: Counter = Counter()
    while True:
        line = f.readline()
        if line:
            if "httpx" not in line and EVENT_LINE.search(line):
                message = line.strip()[24:]
                if time.time() - last_seen.get(message, 0) < DEDUP_S:
                    suppressed[message] += 1  # e.g. a burst of asyncio socket warnings after a network blip
                    continue
                last_seen[message] = time.time()
                extra = f"  (+{suppressed.pop(message)} similar in the last {DEDUP_S // 60} min)" if suppressed[message] else ""
                print(line.strip()[11:200] + extra, flush=True)  # drop the date, keep time + message
            continue
        if time.time() >= next_check:
            next_check = time.time() + check_every_s
            up = bool(find_processes("liveclaim.collector.run", "watch"))
            if not up and not watcher_reported:
                print(f"{datetime.now():%H:%M:%S} WATCHER NOT RUNNING", flush=True)
            watcher_reported = not up
            for mount, free, level in disk_report():
                if level != "ok" and mount not in disk_reported:
                    print(f"{datetime.now():%H:%M:%S} DISK {mount} {free:.0f} GB free [{level}]", flush=True)
                    disk_reported.add(mount)
        time.sleep(1)


def cmd_kill_after(minutes: float) -> None:
    """Hidden helper for stop --within: wait (wall clock), then end any watcher still running."""
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        time.sleep(min(30, max(deadline - time.time(), 0)))
    for pid, _ in find_processes("liveclaim.collector.run", "watch"):
        os.kill(pid, signal.SIGTERM)


async def cmd_wrapup(cfg: CollectorConfig, delete_raw: bool) -> None:
    watcher_up = bool(find_processes("liveclaim.collector.run", "watch"))
    if watcher_up:
        print("note: a watcher is still running; only finished sessions are wrapped up")
    for d in active_recordings(cfg):
        if not watcher_up or is_stale(d):
            m = recover_interrupted(d)
            print(f"recovered interrupted {d.name}: {m['duration_s'] / 60:.0f} min, {m['events']['count']} events")
    finished = sorted(m.parent for m in cfg.staging_dir.glob("*/manifest.json"))
    for d in finished:
        if not (d / PROCESSED_FILE).exists():
            print(f"post-processing {d.name} ...", flush=True)
            try:
                await asyncio.to_thread(process_session, d, 4)
            except SessionBusy:
                print(f"  {d.name} is being post-processed by the watcher; left for later")
    await screen_pending([cfg.staging_dir, cfg.archive_dir], ProductCatalog(cfg.catalog_path))
    archived, failed, later = 0, [], []
    for d in finished:
        if (d / ARCHIVED_FILE).exists() and not delete_raw:
            continue
        if not (d / PROCESSED_FILE).exists():
            later.append(d.name)  # being post-processed (by the watcher) or failed earlier
            continue
        problems = verify_processed(d)
        if problems and repair_killed_parts(d):
            print(f"repaired the video header of {d.name}; re-checking")
            problems = verify_processed(d)
        if problems:
            failed.append((d.name, problems))
            continue
        rec = archive_session(d, cfg.archive_dir, delete_raw=delete_raw)
        archived += 1
        print(f"archived {d.name}: {rec['archived_mb']:.0f} MB to D:"
              + (f", raw video deleted ({rec['raw_video_mb']:.0f} MB freed)" if delete_raw else ""))
        _, flags = audit_session(cfg.archive_dir / d.name)
        for flag in flags:
            print(f"  quality flag: {flag}")
    for name, problems in failed:
        print(f"NOT archived {name}: {'; '.join(problems)}")
    for name in later:
        print(f"left for later (not post-processed yet): {name}")
    print(f"\n{archived} session(s) archived, {len(failed)} need attention, {len(later)} left for later\n")
    cmd_status(cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--until", default="01:00", help="HH:MM: no new sessions afterwards (default 01:00)")
    s.add_argument("--pilot", action="store_true")
    s.add_argument("--max-parallel", type=int, default=Limits.max_parallel,
                   help=f"sessions recorded at once (default {Limits.max_parallel})")
    s.add_argument("--ahead-slots", type=int, default=Limits.ahead_slots,
                   help=f"slots over-recorded groups may hold together (default {Limits.ahead_slots})")
    s.add_argument("--handover", action="store_true",
                   help="start while a draining watcher finishes its sessions (no gap, no duplicates)")
    sub.add_parser("status")
    st = sub.add_parser("stop")
    st.add_argument("--now", action="store_true", help="end running sessions now instead of letting them finish")
    st.add_argument("--within", type=float, help="let sessions finish if they can within MINUTES, then end them")
    w = sub.add_parser("wrapup")
    w.add_argument("--keep-raw", action="store_true", help="keep the staging copy (incl. raw video) after archiving")
    sub.add_parser("events", help="stream events worth acting on (for Claude Code's Monitor)")
    k = sub.add_parser("kill-after", help=argparse.SUPPRESS)
    k.add_argument("minutes", type=float)
    args = ap.parse_args()
    os.chdir(PROJECT_ROOT)  # paths (.env, data/, private/) are relative to the project root
    cfg = CollectorConfig.from_env()
    if args.cmd == "start":
        cmd_start(cfg, args.until, args.pilot, args.max_parallel, args.handover, args.ahead_slots)
    elif args.cmd == "status":
        cmd_status(cfg)
    elif args.cmd == "stop":
        cmd_stop(cfg, args.now, args.within)
    elif args.cmd == "events":
        cmd_events(cfg)
    elif args.cmd == "kill-after":
        cmd_kill_after(args.minutes)
    else:
        asyncio.run(cmd_wrapup(cfg, delete_raw=not args.keep_raw))


if __name__ == "__main__":
    main()
