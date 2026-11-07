"""Layer D (docs/02-du-lieu.md §5.7): hand-corrected reference transcripts for T1.

    uv run python scripts/layer_d.py select     # dataset/layer_d.json: 12 segments of 5 minutes
    uv run python scripts/layer_d.py serve      # correction page on http://localhost:28099
    uv run python scripts/layer_d.py status     # progress and tag errors

Six segments from train channels (hotword tuning) come first, then one from each test channel
(reported WER). Every edit is appended to data/labeling/layer_d/corrections.jsonl on the spot; the
last line of an utterance wins, so nothing is lost when the browser closes. The page shows the
session catalog and the keyframe nearest each utterance, to help with names. Unsure names are marked
rather than researched at length (docs/annotation-guideline.md §4); `status` lists them.
"""

import argparse
import bisect
import json
import random
import re
import time
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import soundfile as sf

ARCHIVE = Path("/mnt/d/liveclaim/sessions")
WINDOWS = Path("dataset/windows.json")
SELECTION = Path("dataset/layer_d.json")
TRANSCRIPTS = Path("data/transcripts/phowhisper")
CATALOGS = Path("data/derived/catalog")
WORK = Path("data/labeling/layer_d")
PAGE = Path(__file__).with_name("layer_d.html")
SEED = 363
SEGMENT_MS = 300_000
TRAIN_PER_GROUP = 2
PORT = 28099


def pick_windows(windows: list[dict], rng: random.Random) -> list[dict]:
    """One window per test channel, and TRAIN_PER_GROUP train channels per group, in a fixed draw."""
    def by_channel(split: str, group: str) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for w in windows:
            if w["split"] == split and w["group"] == group:
                out.setdefault(w["channel"], []).append(w)
        return dict(sorted(out.items()))

    groups = sorted({w["group"] for w in windows})
    train, test = [], []
    for group in groups:
        channels = by_channel("train", group)
        train += [rng.choice(channels[c]) for c in rng.sample(list(channels), TRAIN_PER_GROUP)]
        test += [rng.choice(ws) for ws in by_channel("test", group).values()]
    return train + test


def segment_of(window: dict, utterances: list[dict], rng: random.Random, window_ms: int) -> dict:
    """A random 5 minutes inside the window, with the utterances that start there."""
    start = window["session_start_ms"] + rng.randrange(0, window_ms - SEGMENT_MS + 1, 1000)
    end = start + SEGMENT_MS
    return {"split": window["split"], "channel": window["channel"], "group": window["group"],
            "window_id": window["window_id"], "session_id": window["session_id"], "start_ms": start, "end_ms": end,
            "utterances": [u["utterance_id"] for u in utterances if start <= u["session_ms"] < end]}


def read_utterances(session_id: str) -> list[dict]:
    lines = (ARCHIVE / session_id / "utterances.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def select() -> None:
    data = json.loads(WINDOWS.read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    segments = [segment_of(w, read_utterances(w["session_id"]), rng, data["window_ms"])
                for w in pick_windows(data["windows"], rng)]
    out = {"version": 1, "date": date.today().isoformat(), "seed": SEED, "segment_ms": SEGMENT_MS, "segments": segments}
    SELECTION.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for s in segments:
        print(s["split"], s["channel"], s["group"], len(s["utterances"]), "utterances")


def cut_clips(segment: dict) -> None:
    (WORK / "audio").mkdir(parents=True, exist_ok=True)
    wanted = set(segment["utterances"])
    session = ARCHIVE / segment["session_id"]
    for u in read_utterances(segment["session_id"]):
        clip = WORK / "audio" / f"{u['utterance_id']}.flac"
        if u["utterance_id"] in wanted and not clip.exists():
            audio, _ = sf.read(str(session / f"audio16k_{u['part']:02d}.flac"), start=u["start_ms"] * 16,
                               stop=u["end_ms"] * 16, dtype="int16")
            sf.write(str(clip), audio, 16000, format="FLAC", subtype="PCM_16")


def saved_edits(path: Path) -> dict[str, dict]:
    """The last saved line of each utterance."""
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["utterance_id"]: r for r in rows}


def tag_errors(text: str) -> bool:
    """True when <e> tags do not pair up, nest, or hold nothing."""
    depth = 0
    for tag in re.findall(r"</?e>", text):
        depth += 1 if tag == "<e>" else -1
        if depth not in (0, 1):
            return True
    return depth != 0 or bool(re.search(r"<e>\s*</e>", text))


def unsure_entities(text: str) -> list[str]:
    """Entities written as heard, marked with "?" before the closing tag."""
    return re.findall(r"<e>([^<]*\?)</e>", text)


def nearest_frame(frames: list[dict], times: list[int], ms: int) -> str | None:
    """File name of the keyframe closest to a session time."""
    if not frames:
        return None
    i = bisect.bisect_left(times, ms)
    best = min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - ms))
    return Path(frames[best]["file"]).name


def session_frames(session_id: str) -> tuple[list[dict], list[int]]:
    path = ARCHIVE / session_id / "keyframes.jsonl"
    frames = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return frames, [f["session_ms"] for f in frames]


def catalog_names(session_id: str) -> list[str]:
    path = CATALOGS / f"{session_id}.json"
    if not path.exists():
        return []
    products = json.loads(path.read_text(encoding="utf-8"))["products"]
    return [p["name"] for p in products if p.get("name")]


def page_data() -> dict:
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    saved = saved_edits(WORK / "corrections.jsonl")
    segments = []
    for i, seg in enumerate(selection["segments"], 1):
        lines = (TRANSCRIPTS / f"{seg['session_id']}.jsonl").read_text(encoding="utf-8").splitlines()
        text = {r["utterance_id"]: r["text"] for r in map(json.loads, lines)}
        utts = {u["utterance_id"]: u for u in read_utterances(seg["session_id"])}
        frames, frame_times = session_frames(seg["session_id"])
        rows = [{"id": u, "ms": utts[u]["session_ms"] - seg["start_ms"], "asr": text.get(u, ""),
                 "text": saved.get(u, {}).get("text", text.get(u, "")), "done": saved.get(u, {}).get("done", False),
                 "frame": nearest_frame(frames, frame_times, utts[u]["session_ms"] + utts[u]["duration_ms"] // 2)}
                for u in seg["utterances"]]
        segments.append({"n": i, "split": seg["split"], "channel": seg["channel"], "session": seg["session_id"],
                         "catalog": catalog_names(seg["session_id"]), "rows": rows})
    return {"segments": segments}


def frame_path(url: str) -> Path:
    """/frame/<session>/<file> to the archived keyframe; anything else maps to a path that is absent."""
    session, _, name = url.rpartition("/")
    session = session.rpartition("/")[2]
    if re.fullmatch(r"CH\w+", session) and re.fullmatch(r"[\w-]+\.jpg", name):
        return ARCHIVE / session / "keyframes" / name
    return ARCHIVE / "no-such-file"


class Handler(BaseHTTPRequestHandler):
    def reply(self, body: bytes, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/data":
            self.reply(json.dumps(page_data(), ensure_ascii=False).encode(), "application/json")
        elif self.path.startswith("/audio/") and (clip := WORK / "audio" / Path(self.path).name).exists():
            self.reply(clip.read_bytes(), "audio/flac")
        elif self.path.startswith("/frame/") and (frame := frame_path(self.path)).exists():
            self.reply(frame.read_bytes(), "image/jpeg")
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        row = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        line = {"utterance_id": row["id"], "text": row["text"], "done": bool(row["done"]), "saved_at": int(time.time())}
        with (WORK / "corrections.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.reply(b"{}", "application/json")

    def log_message(self, *args) -> None:
        pass


def serve() -> None:
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    for seg in selection["segments"]:
        cut_clips(seg)
    print(f"http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


def status() -> None:
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    saved = saved_edits(WORK / "corrections.jsonl")
    total = done = 0
    unsure: list[str] = []
    gaps = 0
    for i, seg in enumerate(selection["segments"], 1):
        rows = [saved.get(u) for u in seg["utterances"]]
        finished = sum(1 for r in rows if r and r["done"])
        bad = [r["utterance_id"] for r in rows if r and tag_errors(r["text"])]
        total += len(rows)
        done += finished
        for r in filter(None, rows):
            unsure += unsure_entities(r["text"])
            gaps += r["text"].count("[?]")
        print(f"{i:2} {seg['split']:5} {seg['channel']:6} {finished}/{len(rows)}" + (f"  tag errors: {bad}" if bad else ""))
    print(f"{done}/{total} utterances done, {gaps} unheard parts [?], {len(unsure)} unsure names")
    if unsure:
        print("unsure names:", "; ".join(sorted(set(unsure))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["select", "serve", "status"])
    {"select": select, "serve": serve, "status": status}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
