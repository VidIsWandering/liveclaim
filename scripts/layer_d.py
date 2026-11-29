"""Layer D (docs/02-du-lieu.md §5.7): hand-corrected reference transcripts for T1.

    uv run python scripts/layer_d.py select     # dataset/layer_d.json: 12 segments of 5 minutes
    uv run python scripts/layer_d.py sample     # the 150 utterances the owner corrects (decided 15/11)
    uv run python scripts/layer_d.py serve      # correction page on http://localhost:28099
    uv run python scripts/layer_d.py status     # progress, tag errors, proposal accuracy
    uv run python scripts/layer_d.py hypotheses # second ASR opinion for the train segments
    uv run python scripts/layer_d.py brief 1    # s1.txt, the input of a proposal run
    uv run python scripts/layer_d.py check 1    # validate proposals_s1.jsonl
    uv run python scripts/layer_d.py names FILE # append confirmed name spellings ([utterance, old, new] in JSON)

Six segments from train channels (hotword tuning) come first, then one from each test channel
(reported WER). Since 15/11 only a sample is corrected: 20 random utterances of each test segment
(reported WER) and 15 of each of the two drafted train segments (hotword tuning); the page shows only
those. An utterance whose words cannot be made out at all is marked "unclear": it is left out of WER and
the count is reported. Every edit is appended to data/labeling/layer_d/corrections.jsonl on the spot; the
last line of an utterance wins, so nothing is lost when the browser closes. The page shows the
session catalog and the keyframe nearest each utterance, to help with names. Unsure names are marked
rather than researched at length (docs/annotation-guideline.md §4); `status` lists them.

Claude can draft a segment (scripts/prompts/layer_d_segment.md) but cannot hear it: the owner listens
to every utterance and the audio decides. A saved edit always wins over a proposal. Train segments get
a draft from PhoWhisper, Zipformer without hotwords, catalog and keyframes. Test segments report WER
of those same models, so they get no Zipformer hypothesis and no word corrections, only entity tags.
"""

import argparse
import bisect
import difflib
import io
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
TEST_SAMPLE = 20  # utterances corrected per test segment
TRAIN_SAMPLE = {1: 15, 2: 15}  # segment number -> utterances corrected; the two segments with drafts
PORT = 28099
ZIPFORMER = Path("models/asr/sherpa-onnx-zipformer-vi-int8-2025-04-20")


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


def sample_segment(utterances: list[str], n: int, done: set[str], rng: random.Random) -> list[str]:
    """n utterances of a segment, in spoken order; ones the owner already worked on are kept."""
    kept = [u for u in utterances if u in done][:n]
    rest = [u for u in utterances if u not in done]
    picked = set(kept) | set(rng.sample(rest, min(n - len(kept), len(rest))))
    return [u for u in utterances if u in picked]


def sample() -> None:
    """Adds `sample` to every segment of the selection. `utterances` stays whole, so the drafts, which
    are numbered by position in it, still line up."""
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    done = set(saved_edits(WORK / "corrections.jsonl"))  # finished or begun
    rng = random.Random(SEED)
    for i, seg in enumerate(selection["segments"], 1):
        n = TEST_SAMPLE if seg["split"] == "test" else TRAIN_SAMPLE.get(i, 0)
        seg["sample"] = sample_segment(seg["utterances"], n, done, rng)
        print(i, seg["split"], seg["channel"], f"{len(seg['sample'])}/{len(seg['utterances'])}")
    selection.update(version=2, sampled=date.today().isoformat())
    SELECTION.write_text(json.dumps(selection, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(sum(len(s["sample"]) for s in selection["segments"]), "utterances to correct")


def shown(seg: dict) -> list[str]:
    """The utterances the owner corrects: the sample when there is one, else the whole segment."""
    return seg["sample"] if "sample" in seg else seg["utterances"]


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


def proposals(n: int) -> dict[int, dict]:
    path = WORK / f"proposals_s{n}.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["u"]: r for r in rows}


def plain_words(text: str) -> list[str]:
    """Words for comparing drafts: no tags, no unsure marks, lower case, no punctuation."""
    return re.sub(r"[^\w\s]", " ", re.sub(r"</?e>", " ", text)).lower().split()


def marked_words(asr: str, proposal: str, second: str = "") -> list[list]:
    """PhoWhisper's words with a flag: 0 kept, 1 changed to what the second ASR also heard, 2 changed to
    words neither ASR produced, a guess from context that needs the closest listening."""
    a, b = plain_words(asr), plain_words(proposal)
    heard = set(plain_words(second))
    out = [[w, 0] for w in a]
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            flag = 1 if all(w in heard for w in b[j1:j2]) else 2
            for i in range(i1, i2):
                out[i][1] = flag
    return out


def second_opinion() -> dict[str, str]:
    path = WORK / "zipformer.jsonl"
    if not path.exists():
        return {}
    return {r["utterance_id"]: r["text"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def page_data(sampled: bool = True) -> dict:
    """Segments and rows for the page. With `sampled`, rows outside the sample and segments with an
    empty sample are left out; `brief` and `check` read whole segments."""
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    saved = saved_edits(WORK / "corrections.jsonl")
    second = second_opinion()
    segments = []
    for i, seg in enumerate(selection["segments"], 1):
        keep = set(shown(seg)) if sampled else set(seg["utterances"])
        if not keep:
            continue
        lines = (TRANSCRIPTS / f"{seg['session_id']}.jsonl").read_text(encoding="utf-8").splitlines()
        text = {r["utterance_id"]: r["text"] for r in map(json.loads, lines)}
        utts = {u["utterance_id"]: u for u in read_utterances(seg["session_id"])}
        frames, frame_times = session_frames(seg["session_id"])
        drafts = proposals(i)
        rows = []
        for k, u in enumerate(seg["utterances"]):
            if u not in keep:
                continue
            draft = drafts.get(k, {})
            asr = text.get(u, "")
            first = draft.get("text", asr)
            rows.append({"id": u, "ms": utts[u]["session_ms"] - seg["start_ms"], "asr": asr,
                         "text": saved.get(u, {}).get("text", first), "done": saved.get(u, {}).get("done", False),
                         "unclear": saved.get(u, {}).get("unclear", False),
                         "frame": nearest_frame(frames, frame_times, utts[u]["session_ms"] + utts[u]["duration_ms"] // 2),
                         "marks": marked_words(asr, first, second.get(u, "")) if plain_words(asr) != plain_words(first) else None,
                         "draft": first,
                         "listen": draft.get("listen", []), "why": draft.get("why", "")})
        segments.append({"n": i, "split": seg["split"], "channel": seg["channel"], "session": seg["session_id"],
                         "catalog": catalog_names(seg["session_id"]), "rows": rows})
    return {"segments": segments}


def wav_bytes(clip: Path) -> bytes:
    audio, rate = sf.read(str(clip), dtype="int16")
    out = io.BytesIO()
    sf.write(out, audio, rate, format="WAV", subtype="PCM_16")
    return out.getvalue()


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
        elif self.path.startswith("/audio/") and (clip := WORK / "audio" / f"{Path(self.path).stem}.flac").exists():
            if self.path.endswith(".wav"):  # the page seeks inside a clip, and WAV seeks exactly
                self.reply(wav_bytes(clip), "audio/wav")
            else:
                self.reply(clip.read_bytes(), "audio/flac")
        elif self.path.startswith("/frame/") and (frame := frame_path(self.path)).exists():
            self.reply(frame.read_bytes(), "image/jpeg")
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        row = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        line = {"utterance_id": row["id"], "text": row["text"], "done": bool(row["done"]),
                "unclear": bool(row.get("unclear")), "saved_at": int(time.time())}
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


def hypotheses() -> None:
    """Zipformer without hotwords on the train segments: an opinion independent of PhoWhisper and of
    the catalog. Test segments are left out, so their reference is not anchored to a model under test."""
    from liveclaim.services.asr import load_recognizer

    recognizer = load_recognizer(ZIPFORMER, 4, 0.0)
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    ids = [u for s in selection["segments"] if s["split"] == "train" for u in s["utterances"]]
    with (WORK / "zipformer.jsonl").open("w", encoding="utf-8") as f:
        for i in range(0, len(ids), 16):
            streams = []
            for u in ids[i:i + 16]:
                audio, _ = sf.read(str(WORK / "audio" / f"{u}.flac"), dtype="float32")
                stream = recognizer.create_stream()
                stream.accept_waveform(16000, audio)
                streams.append(stream)
            recognizer.decode_streams(streams)
            for u, s in zip(ids[i:i + 16], streams, strict=True):
                f.write(json.dumps({"utterance_id": u, "text": s.result.text.lower()}, ensure_ascii=False) + "\n")
    print(f"{len(ids)} utterances")


def brief(n: int) -> None:
    """The input of a proposal run: catalog, sampled keyframes, and both hypotheses of each utterance."""
    seg = page_data(sampled=False)["segments"][n - 1]
    meta = json.loads(SELECTION.read_text(encoding="utf-8"))["segments"][n - 1]
    hypothesis = second_opinion()
    out = [f"Đoạn {n} | {meta['session_id']} | nhóm {meta['group']} | tập {meta['split']}", "", "Danh mục phiên:"]
    out += [f"- {name}" for name in seg["catalog"]] or ["(trống)"]
    frames = sorted({r["frame"] for r in seg["rows"] if r["frame"]})
    root = ARCHIVE / meta["session_id"] / "keyframes"
    out += ["", "Khung hình mẫu (mở khi cần nhận tên trên bao bì):"]
    out += [str(root / f) for f in frames[::max(1, len(frames) // 6)][:6]]
    out += ["", "Câu nói (P: PhoWhisper, Z: Zipformer):"]
    for k, row in enumerate(seg["rows"]):
        out += [f"{k} | {row['ms'] // 60000:02d}:{row['ms'] // 1000 % 60:02d} | khung {row['frame']}", f"P: {row['asr']}"]
        if row["id"] in hypothesis:
            out.append(f"Z: {hypothesis[row['id']]}")
    (WORK / f"s{n}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{WORK / f's{n}.txt'}: {len(seg['rows'])} utterances")


def check(n: int) -> None:
    """Every utterance proposed once, tags well formed, spoken form kept."""
    rows = page_data(sampled=False)["segments"][n - 1]["rows"]
    drafts = proposals(n)
    problems = [f"missing u{k}" for k in range(len(rows)) if k not in drafts]
    for k, draft in drafts.items():
        if tag_errors(draft["text"]):
            problems.append(f"u{k}: tags")
        if re.search(r"\d", re.sub(r"<e>.*?</e>", " ", draft["text"])):
            problems.append(f"u{k}: digits outside a name")
    changed = sum(plain_words(rows[k]["asr"]) != plain_words(d["text"]) for k, d in drafts.items() if k < len(rows))
    print(f"{len(drafts)}/{len(rows)} proposed, {changed} changed from PhoWhisper,", problems or "no problems")


def draft_accuracy(rows: list[dict]) -> tuple[int, int, int]:
    """Over finished utterances the draft changed: how many stayed as drafted, how many words the draft
    changed, how many of those words the owner changed back or corrected further."""
    kept = changed = wrong = 0
    for row in rows:
        marks = row["marks"]
        if not row["done"] or not marks:
            continue
        final = plain_words(row["text"])
        draft = plain_words(row["draft"])
        kept += final == draft
        changed += 1
        matcher = difflib.SequenceMatcher(None, draft, final, autojunk=False)
        wrong += sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal")
    return kept, changed, wrong


def status() -> None:
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    saved = saved_edits(WORK / "corrections.jsonl")
    total = done = unclear = 0
    unsure: list[str] = []
    gaps = 0
    for i, seg in enumerate(selection["segments"], 1):
        if not shown(seg):
            continue
        rows = [saved.get(u) for u in shown(seg)]
        finished = sum(1 for r in rows if r and r["done"])
        unclear += sum(1 for r in rows if r and r["done"] and r.get("unclear"))
        bad = [r["utterance_id"] for r in rows if r and tag_errors(r["text"])]
        total += len(rows)
        done += finished
        for r in filter(None, rows):
            unsure += unsure_entities(r["text"])
            gaps += r["text"].count("[?]")
        print(f"{i:2} {seg['split']:5} {seg['channel']:6} {finished}/{len(rows)}" + (f"  tag errors: {bad}" if bad else ""))
    print(f"{done}/{total} utterances done, {unclear} unclear (left out of WER), {gaps} unheard parts [?], "
          f"{len(unsure)} unsure names")
    for seg in page_data()["segments"]:
        kept, changed, wrong = draft_accuracy(seg["rows"])
        if changed:
            print(f"segment {seg['n']}: of {changed} drafted changes finished, {kept} kept as drafted, "
                  f"{wrong} words corrected after the draft")
    if unsure:
        print("unsure names:", "; ".join(sorted(set(unsure))))


def fix_names(texts: dict[str, str], fixes: list[list[str]]) -> dict[str, str]:
    """Utterance -> text after the [utterance, old, new] replacements (guideline §4: the spellings Claude proposed
    for names written as heard, once the owner confirms them). Each old text must be there."""
    out: dict[str, str] = {}
    for u, old, new in fixes:
        text = out.get(u, texts[u])
        if old not in text:
            raise ValueError(f"{u}: {old!r} not in the saved text")
        out[u] = text.replace(old, new)
    return out


def names(path: Path) -> None:
    """Append one line per fixed utterance to corrections.jsonl; the earlier lines stay as history."""
    corrections = WORK / "corrections.jsonl"
    saved = saved_edits(corrections)
    fixed = fix_names({u: r["text"] for u, r in saved.items()}, json.loads(path.read_text(encoding="utf-8")))
    with corrections.open("a", encoding="utf-8") as f:
        for u, text in fixed.items():
            row = saved[u] | {"text": text, "saved_at": int(time.time()), "by": f"name spellings, {path.name}"}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(fixed)} utterances updated")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["select", "sample", "serve", "status", "hypotheses", "brief", "check", "names"])
    ap.add_argument("segment", nargs="?", help="segment number, for brief and check; the JSON file, for names")
    args = ap.parse_args()
    if args.cmd == "names":
        names(Path(args.segment))
    elif args.cmd in ("brief", "check"):
        args.segment = int(args.segment)
        {"brief": brief, "check": check}[args.cmd](args.segment)
    else:
        {"select": select, "sample": sample, "serve": serve, "status": status, "hypotheses": hypotheses}[args.cmd]()


if __name__ == "__main__":
    main()
