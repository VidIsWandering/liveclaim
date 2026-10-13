"""Post-process recorded sessions: audio for ASR, VAD utterances, keyframes, evidence video.

One ffmpeg pass per video part (decode once, four outputs):

    audio_NN.m4a         original AAC, stream copy (archival audio)
    audio16k_NN.flac     16 kHz mono (ASR / VAD input)
    keyframes/NN_KKKKK.jpg  one frame every 5 s, 540x960
    evidence_NN.mp4      480 px wide, 10 fps, for labeling and alert evidence

then Silero VAD (sherpa-onnx) finds speech. Livestream hosts talk over background music almost
without pause, so VAD alone yields minute-long segments; those are split at the quietest point
(usually a breath between phrases) so that every utterance lasts at most 15 s. Every timestamp is
``session_ms``: milliseconds since the session started (manifest ``started_ms``), the clock
the events use too (``recv_ms - started_ms``).

    uv run python -m liveclaim.collector.postprocess data/staging [--threads 4]
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx
import soundfile as sf

PROCESSED_FILE = "processed.json"
LOCK_FILE = ".postprocess.lock"
BUSY_EXIT_CODE = 75  # EX_TEMPFAIL: another process is post-processing this session


class SessionBusy(RuntimeError):
    """Another process holds the session's post-processing lock."""


@contextlib.contextmanager
def session_lock(session_dir: Path) -> Iterator[None]:
    """Exclusive, non-blocking lock per session; released automatically if the process dies."""
    with (session_dir / LOCK_FILE).open("a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SessionBusy(session_dir.name) from exc
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def is_locked(session_dir: Path) -> bool:
    try:
        with session_lock(session_dir):
            return False
    except SessionBusy:
        return True
KEYFRAME_INTERVAL_S = 5
SAMPLE_RATE = 16000
VAD_MODEL = Path("models/vad/silero_vad.onnx")


@dataclass(frozen=True)
class VadSettings:
    threshold: float = 0.5
    min_silence_s: float = 0.3
    min_speech_s: float = 0.25
    max_speech_s: float = 15.0  # hard limit, enforced by split_long_segments
    min_split_s: float = 6.0  # never cut a long segment into pieces shorter than this
    min_utterance_s: float = 1.0  # shorter segments are merged into a neighbour when the pause is short
    merge_gap_s: float = 0.5
    drop_below_s: float = 0.5  # fillers and clicks that could not be merged are dropped


def ffmpeg_command(src: Path, out: Path, part: int, threads: int) -> list[str]:
    nn = f"{part:02d}"
    return [
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-threads", str(threads), "-i", str(src),
        "-map", "0:a:0", "-vn", "-c:a", "copy", str(out / f"audio_{nn}.m4a"),
        # FLAC has no timestamps: fill dropouts in the stream with silence so that sample positions stay on
        # the video timeline (without it, 13/10 CH40 drifted 31 s and utterance times shifted with it).
        "-map", "0:a:0", "-vn", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-sample_fmt", "s16", "-c:a", "flac", str(out / f"audio16k_{nn}.flac"),
        "-map", "0:v:0", "-an", "-vf", f"fps=1/{KEYFRAME_INTERVAL_S},scale=540:-2", "-q:v", "4",
        str(out / "keyframes" / f"{nn}_%05d.jpg"),
        "-map", "0:v:0", "-map", "0:a:0", "-vf", "scale=480:-2,fps=10", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "30", "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", str(out / f"evidence_{nn}.mp4"),
    ]


def frame_energy(samples: np.ndarray, frame_ms: int = 20, smooth_frames: int = 5) -> np.ndarray:
    """Smoothed RMS energy per frame (frame index i covers [i*frame_ms, (i+1)*frame_ms))."""
    n = SAMPLE_RATE * frame_ms // 1000
    frames = samples[: len(samples) // n * n].reshape(-1, n)
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    return np.convolve(rms, np.ones(smooth_frames) / smooth_frames, mode="same")


def split_long_segments(segments: list[tuple[int, int]], energy: np.ndarray, settings: VadSettings,
                        frame_ms: int = 20) -> list[tuple[int, int]]:
    """Cut segments longer than max_speech_s at the lowest-energy frame between min_split_s and max_speech_s."""
    max_ms, min_ms = int(settings.max_speech_s * 1000), int(settings.min_split_s * 1000)
    out = []
    for start, end in segments:
        while end - start > max_ms:
            lo, hi = (start + min_ms) // frame_ms, min(start + max_ms, end - min_ms) // frame_ms
            if hi <= lo or lo >= len(energy):
                cut = start + max_ms
            else:
                cut = (lo + int(np.argmin(energy[lo:min(hi + 1, len(energy))]))) * frame_ms
            out.append((start, cut))
            start = cut
        out.append((start, end))
    return out


def merge_short_segments(segments: list[tuple[int, int]], settings: VadSettings) -> list[tuple[int, int]]:
    """Fold segments under min_utterance_s into the previous one across short pauses (keeping the
    15 s cap), then drop what is still shorter than drop_below_s."""
    min_ms, gap_ms = settings.min_utterance_s * 1000, settings.merge_gap_s * 1000
    max_ms, drop_ms = settings.max_speech_s * 1000, settings.drop_below_s * 1000
    out: list[list[int]] = []
    for start, end in segments:
        if out:
            last = out[-1]
            short = (end - start) < min_ms or (last[1] - last[0]) < min_ms
            if short and start - last[1] <= gap_ms and end - last[0] <= max_ms:
                last[1] = end
                continue
        out.append([start, end])
    return [(a, b) for a, b in out if b - a >= drop_ms]


def detect_speech(flac: Path, settings: VadSettings, num_threads: int = 1) -> list[tuple[int, int]]:
    """Return (start_ms, end_ms) speech segments within one audio file, none longer than max_speech_s."""
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(VAD_MODEL)
    cfg.silero_vad.threshold = settings.threshold
    cfg.silero_vad.min_silence_duration = settings.min_silence_s
    cfg.silero_vad.min_speech_duration = settings.min_speech_s
    cfg.silero_vad.max_speech_duration = settings.max_speech_s
    cfg.sample_rate = SAMPLE_RATE
    cfg.num_threads = num_threads
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=600)
    window = cfg.silero_vad.window_size
    segments = []

    def drain() -> None:
        while not vad.empty():
            seg = vad.front
            start = seg.start * 1000 // SAMPLE_RATE
            segments.append((start, start + len(seg.samples) * 1000 // SAMPLE_RATE))
            vad.pop()

    samples, _ = sf.read(str(flac), dtype="float32")
    for i in range(0, len(samples) - window + 1, window):
        vad.accept_waveform(samples[i:i + window])
        if i % (window * 200) == 0:
            drain()
    vad.flush()
    drain()
    return merge_short_segments(split_long_segments(segments, frame_energy(samples), settings), settings)


DEFAULT_VAD = VadSettings()


def write_utterances(session_dir: Path, manifest: dict[str, Any], vad: VadSettings) -> list[dict[str, Any]]:
    """Run VAD over each part's 16 kHz audio and write utterances.jsonl (session-relative times)."""
    utterances = []
    for i, part in enumerate(manifest["video_parts"]):
        offset_ms = part["started_ms"] - manifest["started_ms"]
        for start, end in detect_speech(session_dir / f"audio16k_{i:02d}.flac", vad):
            utterances.append({"part": i, "start_ms": start, "end_ms": end,
                               "session_ms": offset_ms + start, "duration_ms": end - start})
    for k, u in enumerate(utterances):
        u["utterance_id"] = f"{manifest['session_id']}_u{k:05d}"
    with (session_dir / "utterances.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(u) + "\n" for u in utterances)
    return utterances


def redo_vad(session_dir: Path, vad: VadSettings = DEFAULT_VAD) -> dict[str, Any]:
    """Recompute utterances of an already processed session (no video decoding)."""
    with session_lock(session_dir):
        return _redo_vad(session_dir, vad)


def _redo_vad(session_dir: Path, vad: VadSettings) -> dict[str, Any]:
    manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    result = json.loads((session_dir / PROCESSED_FILE).read_text(encoding="utf-8"))
    utterances = write_utterances(session_dir, manifest, vad)
    result.update(utterances=len(utterances),
                  speech_minutes=round(sum(u["duration_ms"] for u in utterances) / 60000, 1))
    result["settings"]["vad"] = vad.__dict__
    (session_dir / PROCESSED_FILE).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def process_session(session_dir: Path, threads: int = 4, vad: VadSettings = DEFAULT_VAD) -> dict[str, Any]:
    """Post-process one session; raises SessionBusy if another process is already on it."""
    with session_lock(session_dir):
        return _process_session(session_dir, threads, vad)


def _process_session(session_dir: Path, threads: int, vad: VadSettings) -> dict[str, Any]:
    manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    (session_dir / "keyframes").mkdir(exist_ok=True)
    t0 = time.monotonic()
    keyframes, parts = [], []
    for i, part in enumerate(manifest["video_parts"]):
        src = session_dir / part["file"]
        offset_ms = part["started_ms"] - manifest["started_ms"]
        subprocess.run(ffmpeg_command(src, session_dir, i, threads), check=True)
        for k, jpg in enumerate(sorted((session_dir / "keyframes").glob(f"{i:02d}_*.jpg"))):
            keyframes.append({"file": f"keyframes/{jpg.name}", "session_ms": offset_ms + k * KEYFRAME_INTERVAL_S * 1000})
        parts.append({"part": i, "offset_ms": offset_ms})
    utterances = write_utterances(session_dir, manifest, vad)
    with (session_dir / "keyframes.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(k) + "\n" for k in keyframes)

    speech_ms = sum(u["duration_ms"] for u in utterances)
    result = {
        "session_id": manifest["session_id"],
        "parts": parts,
        "utterances": len(utterances),
        "speech_minutes": round(speech_ms / 60000, 1),
        "keyframes": len(keyframes),
        "sizes_mb": {p.name: round(p.stat().st_size / 1e6, 1) for p in sorted(session_dir.glob("*_??.*"))
                     if p.suffix in (".m4a", ".flac", ".mp4")},
        "keyframes_mb": round(sum(p.stat().st_size for p in (session_dir / "keyframes").glob("*.jpg")) / 1e6, 1),
        "settings": {"keyframe_interval_s": KEYFRAME_INTERVAL_S, "sample_rate": SAMPLE_RATE, "vad": vad.__dict__},
        "processing_s": round(time.monotonic() - t0, 1),
    }
    (session_dir / PROCESSED_FILE).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, help="staging dir with session folders, or one session folder")
    ap.add_argument("--threads", type=int, default=4, help="ffmpeg threads (leave CPU for live recording)")
    ap.add_argument("--force", action="store_true", help="reprocess sessions that were already processed")
    ap.add_argument("--vad-only", action="store_true", help="only recompute utterances of processed sessions")
    args = ap.parse_args()
    sessions = [args.root] if (args.root / "manifest.json").exists() else sorted(
        m.parent for m in args.root.glob("*/manifest.json"))
    for s in sessions:
        if args.vad_only:
            if (s / PROCESSED_FILE).exists():
                r = redo_vad(s)
                print(f"{r['session_id']}: {r['utterances']} utterances, {r['speech_minutes']} min speech")
            continue
        if (s / PROCESSED_FILE).exists() and not args.force:
            continue
        try:
            r = process_session(s, threads=args.threads)
        except SessionBusy:
            print(f"{s.name}: another process is post-processing it; skipped")
            if len(sessions) == 1:
                sys.exit(BUSY_EXIT_CODE)
            continue
        print(f"{r['session_id']}: {r['utterances']} utterances, {r['speech_minutes']} min speech, "
              f"{r['keyframes']} keyframes, {r['processing_s']}s, sizes {r['sizes_mb']} kf {r['keyframes_mb']}MB")


if __name__ == "__main__":
    main()
