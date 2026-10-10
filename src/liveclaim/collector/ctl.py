"""Operate an evening collection run (docs/07-van-hanh-thu-thap.md).

    uv run python -m liveclaim.collector.ctl start [--until 01:00] [--pilot]
    uv run python -m liveclaim.collector.ctl status
    uv run python -m liveclaim.collector.ctl stop [--now]
    uv run python -m liveclaim.collector.ctl wrapup [--delete-raw]

start: pre-flight checks, then the watcher and the live-status observer, detached (closing the
terminal or VS Code does not stop them). stop: by default lets running sessions finish.
wrapup: post-processes and screens finished sessions, archives them to D:, prints the report.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from liveclaim.collector.archive import ARCHIVED_FILE, archive_session, verify_processed
from liveclaim.collector.channels import load_candidates
from liveclaim.collector.config import CollectorConfig
from liveclaim.collector.postprocess import PROCESSED_FILE, process_session
from liveclaim.collector.products import ProductCatalog
from liveclaim.collector.screening import SCREENING_FILE, screen_pending

SELECTED = Path("private/channels/selected.csv")
CANDIDATES = Path("private/channels/candidates.csv")
OBSERVATIONS = Path("private/channels/observations.jsonl")
MIN_FREE_GB = {"/mnt/c": 15, "/mnt/d": 10}  # C: holds the WSL virtual disk with staging data
WARN_FREE_GB = {"/mnt/c": 30, "/mnt/d": 25}


def find_processes(module: str, subcommand: str | None = None) -> list[tuple[int, list[str]]]:
    """Python processes running ``-m <module> [subcommand]`` (wrappers such as timeout excluded)."""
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
        if subcommand is None or subcommand in argv:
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
    print(f"\nrecording now: {len(active)}")
    for d in active:
        started = datetime.strptime(d.name.split("_", 1)[1], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC).timestamp()
        elapsed = (time.time() - started) / 60
        size = sum(p.stat().st_size for p in d.glob("*") if p.is_file()) / 1e6
        events = sum(1 for _ in (d / "events.jsonl").open("rb")) if (d / "events.jsonl").exists() else 0
        print(f"  {d.name:<24}{elapsed:>5.0f} min  {size:>6.0f} MB  {events:>6} events")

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
        lines = [ln for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-4000:]
                 if (" WARNING " in ln or " ERROR " in ln) and "httpx" not in ln]
        if lines:
            print("\nrecent warnings/errors:")
            for ln in lines[-5:]:
                print(f"  {ln[:160]}")


def cmd_start(cfg: CollectorConfig, until: str, pilot: bool) -> None:
    if find_processes("liveclaim.collector.run", "watch"):
        sys.exit("a watcher is already running; see `ctl status`")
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
    watch_cmd = [py, "-m", "liveclaim.collector.run", "watch", str(SELECTED), "--until", until]
    watch_cmd += ["--pilot"] if pilot else []
    observe_cmd = [py, "-m", "liveclaim.collector.observe", str(CANDIDATES), "--out", str(OBSERVATIONS),
                   "--interval", "900", "--until", until]
    for name, cmd in (("watch", watch_cmd), ("observe", observe_cmd)):
        out = (cfg.staging_dir / f"{name}.out").open("a", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
        (cfg.staging_dir / f"{name}.pid").write_text(f"{proc.pid}\n")
        print(f"started {name:<8} pid {proc.pid}")
    print(f"new sessions start until {until}; running ones then finish on their own (up to ~60 min)")


def cmd_stop(now: bool) -> None:
    watchers = find_processes("liveclaim.collector.run", "watch")
    for pid, _ in watchers:
        os.kill(pid, signal.SIGTERM if now else signal.SIGUSR1)
        print(f"watcher {pid}: " + ("stopping now (sessions end early but are finalized)"
                                    if now else "draining (no new sessions; exits when running ones finish)"))
    for pid, _ in find_processes("liveclaim.collector.observe"):
        os.kill(pid, signal.SIGTERM)
        print(f"observer {pid}: stopped")
    if not watchers:
        print("no watcher running")


async def cmd_wrapup(cfg: CollectorConfig, delete_raw: bool) -> None:
    if find_processes("liveclaim.collector.run", "watch"):
        print("note: a watcher is still running; only finished sessions are wrapped up")
    finished = sorted(m.parent for m in cfg.staging_dir.glob("*/manifest.json"))
    for d in finished:
        if not (d / PROCESSED_FILE).exists():
            print(f"post-processing {d.name} ...", flush=True)
            await asyncio.to_thread(process_session, d, 4)
    await screen_pending([cfg.staging_dir], ProductCatalog(cfg.catalog_path))
    archived, failed = 0, []
    for d in finished:
        if (d / ARCHIVED_FILE).exists() and not delete_raw:
            continue
        problems = verify_processed(d)
        if problems:
            failed.append((d.name, problems))
            continue
        rec = archive_session(d, cfg.archive_dir, delete_raw=delete_raw)
        archived += 1
        print(f"archived {d.name}: {rec['archived_mb']:.0f} MB to D:"
              + (f", raw video deleted ({rec['raw_video_mb']:.0f} MB freed)" if delete_raw else ""))
    for name, problems in failed:
        print(f"NOT archived {name}: {'; '.join(problems)}")
    print(f"\n{archived} session(s) archived, {len(failed)} need attention\n")
    cmd_status(cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--until", default="01:00", help="HH:MM: no new sessions afterwards (default 01:00)")
    s.add_argument("--pilot", action="store_true")
    sub.add_parser("status")
    st = sub.add_parser("stop")
    st.add_argument("--now", action="store_true", help="end running sessions now instead of letting them finish")
    w = sub.add_parser("wrapup")
    w.add_argument("--delete-raw", action="store_true", help="after archiving, delete staging copies incl. raw video")
    args = ap.parse_args()
    cfg = CollectorConfig.from_env()
    if args.cmd == "start":
        cmd_start(cfg, args.until, args.pilot)
    elif args.cmd == "status":
        cmd_status(cfg)
    elif args.cmd == "stop":
        cmd_stop(args.now)
    else:
        asyncio.run(cmd_wrapup(cfg, args.delete_raw))


if __name__ == "__main__":
    main()
