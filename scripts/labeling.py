"""Build Label Studio tasks for layers A and B (one task = one 10-minute window) and push them.

    uv run python scripts/labeling.py windows /mnt/d/liveclaim/sessions/CH40_... [...] \
        --per-session 1 --source zipformer --out data/labeling/pilot.jsonl
    uv run python scripts/labeling.py push data/labeling/pilot.jsonl --title "ViLiveClaim A+B pilot"
    uv run python scripts/labeling.py batch --ids CH02_20261012T123024Z_t0923 CH90_20261017T115205Z_t1740 \
        --out data/labeling/main/b00

`batch` turns windows chosen by scripts/select_windows.py (dataset/windows.json) into a batch
directory for proposed labels and the review page (scripts/labeling_review.py): windows.json with
the PhoWhisper utterances, the session catalog and the card pins in window time, audio clips, and
one short text file per window (w<k>.txt) that a proposer reads instead of the JSON. `examples`
writes the reviewed pilot spans of a train window in the proposers' line format (examples_v2.md).

Windows follow docs/02-du-lieu.md §5.1: one starts in the first half hour of the session, one in
the second, at random positions with a fixed seed. The window's audio is cut from the original
AAC track into data/labeling/audio/ (served to Label Studio as local files). Transcripts come from
PhoWhisper (data/transcripts/phowhisper/) or, until those exist, the Zipformer model with the
session catalog as hotwords. Catalogs come from `python -m liveclaim.dataset.catalog`.
Audio clips and tasks contain collected data and stay in data/ (not committed).
"""

import argparse
import json
import os
import random
import subprocess
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

ARCHIVE = Path("/mnt/d/liveclaim/sessions")
LABELING = Path("data/labeling")
CATALOGS = Path("data/derived/catalog")
PHOWHISPER = Path("data/transcripts/phowhisper")
ASR_MODEL = Path("models/asr/sherpa-onnx-zipformer-vi-int8-2025-04-20")
WINDOW_MS = 10 * 60 * 1000
SEED = 363
LS_URL = "http://localhost:28088"


def mmss(ms: int) -> str:
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}"


def window_starts(duration_ms: int, per_session: int, rng: random.Random) -> list[int]:
    """Up to two window starts: one in the first half hour, one in the second (§5.1)."""
    halves = [(0, 30 * 60 * 1000), (30 * 60 * 1000, 60 * 60 * 1000)]
    starts = []
    for lo, hi in halves[:per_session]:
        latest = min(hi, duration_ms) - WINDOW_MS
        if latest >= lo:
            starts.append(rng.randrange(lo, latest + 1, 1000))
    return starts


def hotwords_file(catalog: dict, path: Path) -> Path | None:
    """Brand and product-line words from the catalog names, upper case, for Zipformer hotwords."""
    words = set()
    for p in catalog["products"]:
        name = p.get("name") or ""
        for part in name.replace("(", " ").replace(")", " ").split():
            if part.isascii() and part.isalpha() and len(part) >= 4:
                words.add(part.upper())
    if not words:
        return None
    path.write_text("\n".join(sorted(words)) + "\n", encoding="utf-8")
    return path


def transcribe_zipformer(session: Path, utts: list[dict], catalog: dict) -> list[str]:
    import sherpa_onnx
    import soundfile as sf

    hw = hotwords_file(catalog, LABELING / "hotwords.tmp.txt")
    extra = ({"hotwords_file": str(hw), "hotwords_score": 1.5, "modeling_unit": "bpe",
              "bpe_vocab": str(ASR_MODEL / "bpe.vocab")} if hw else {})
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(next(ASR_MODEL.glob("encoder*.int8.onnx"))), decoder=str(next(ASR_MODEL.glob("decoder*.onnx"))),
        joiner=str(next(ASR_MODEL.glob("joiner*.int8.onnx"))), tokens=str(ASR_MODEL / "tokens.txt"),
        num_threads=4, sample_rate=16000, feature_dim=80, decoding_method="modified_beam_search", **extra)
    audio, _ = sf.read(str(session / "audio16k_00.flac"), dtype="float32")
    streams = []
    for u in utts:
        s = rec.create_stream()
        s.accept_waveform(16000, audio[u["start_ms"] * 16:u["end_ms"] * 16])
        streams.append(s)
    rec.decode_streams(streams)
    return [s.result.text.lower() for s in streams]


def build_windows(sessions: list[Path], per_session: int, source: str) -> list[dict]:
    rng = random.Random(SEED)
    (LABELING / "audio").mkdir(parents=True, exist_ok=True)
    tasks = []
    for session in sessions:
        manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
        catalog = json.loads((CATALOGS / f"{session.name}.json").read_text(encoding="utf-8"))
        all_utts = [json.loads(line) for line in (session / "utterances.jsonl").open(encoding="utf-8")]
        part0 = [u for u in all_utts if u["part"] == 0]
        part_ms = max((u["end_ms"] for u in part0), default=0)
        for k, start in enumerate(window_starts(min(part_ms, int(manifest["duration_s"] * 1000)), per_session, rng)):
            end = start + WINDOW_MS
            utts = [u for u in part0 if u["start_ms"] >= start and u["end_ms"] <= end]
            if source == "phowhisper":
                texts_by_id = {r["utterance_id"]: r["text"] for r in map(json.loads, (PHOWHISPER / f"{session.name}.jsonl").open(encoding="utf-8"))}
                texts = [texts_by_id.get(u["utterance_id"], "") for u in utts]
            else:
                texts = transcribe_zipformer(session, utts, catalog)
            window_id = f"{session.name}_w{k}"
            clip = LABELING / "audio" / f"{window_id}.m4a"
            if not clip.exists():
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start / 1000:.3f}", "-t", f"{WINDOW_MS / 1000:.0f}",
                                "-i", str(session / "audio_00.m4a"), "-c", "copy", str(clip)], check=True)
            products = catalog["products"]
            tasks.append({"data": {
                "window_id": window_id, "session_id": session.name, "group": manifest["group"],
                "window_start_ms": start, "transcript_source": source,
                "title": f"{window_id} | {manifest['group']} | {mmss(start)}–{mmss(end)} của phiên",
                "audio": f"/data/local-files/?d=labeling/audio/{clip.name}",
                "catalog_text": "\n".join(f"{p['code']} [{p['domain_class']}] {p.get('name') or '?'}" for p in products) or "(danh mục trống)",
                "segment_labels": [{"value": p["code"]} for p in products] + [{"value": "NONE"}, {"value": "OUT_OF_DOMAIN"}],
                "product_choices": [{"value": p["code"]} for p in products] + [{"value": "MULTI"}, {"value": "UNKNOWN"}],
                "utterances": [{"time": mmss(u["start_ms"] - start), "text": t, "utterance_id": u["utterance_id"],
                                "start": (u["start_ms"] - start) / 1000, "end": (u["end_ms"] - start) / 1000}
                               for u, t in zip(utts, texts, strict=True)],
            }})
            print(f"{window_id}: {mmss(start)}–{mmss(end)}, {len(utts)} utterances, {len(products)} products")
    return tasks


def build_batch(chosen: list[dict], out: Path) -> None:
    """Windows chosen by scripts/select_windows.py -> <out>/windows.json in the review-page format."""
    out.mkdir(parents=True, exist_ok=True)
    (LABELING / "audio").mkdir(parents=True, exist_ok=True)
    tasks = []
    for k, w in enumerate(chosen, 1):
        session = ARCHIVE / w["session_id"]
        catalog = json.loads((CATALOGS / f"{w['session_id']}.json").read_text(encoding="utf-8"))
        a, s0 = w["part_start_ms"], w["session_start_ms"]
        utts = [u for u in map(json.loads, (session / "utterances.jsonl").open(encoding="utf-8"))
                if u["part"] == w["part"] and u["start_ms"] >= a and u["end_ms"] <= a + WINDOW_MS]
        texts = {r["utterance_id"]: r["text"] for r in map(json.loads, (PHOWHISPER / f"{w['session_id']}.jsonl").open(encoding="utf-8"))}
        clip = LABELING / "audio" / f"{w['window_id']}.m4a"
        if not clip.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a / 1000:.3f}", "-t", f"{WINDOW_MS / 1000:.0f}",
                            "-i", str(session / f"audio_{w['part']:02d}.m4a"), "-c", "copy", str(clip)], check=True)
        products = catalog["products"]
        pins = sorted(([max(0, x - s0), min(WINDOW_MS, y - s0), p["code"]] for p in products
                       for x, y in p.get("pinned") or [] if y > s0 and x < s0 + WINDOW_MS), key=lambda pin: pin[0])
        tasks.append({
            "window": k, "window_id": w["window_id"], "split": w["split"], "method": w["method"], "task_id": None,
            "title": f"{w['window_id']} | {w['group']} | {mmss(s0)}–{mmss(s0 + WINDOW_MS)} của phiên",
            "session_id": w["session_id"], "group": w["group"], "window_start_ms": a,
            "audio": f"labeling/audio/{clip.name}",
            "catalog_text": "\n".join(f"{p['code']} [{p['domain_class']}] {p.get('name') or '?'}" for p in products) or "(danh mục trống)",
            "pins": [[mmss(x), mmss(y), code] for x, y, code in pins],
            "utterances": [{"time": mmss(u["start_ms"] - a), "text": texts.get(u["utterance_id"], ""),
                            "utterance_id": u["utterance_id"], "start": (u["start_ms"] - a) / 1000, "end": (u["end_ms"] - a) / 1000}
                           for u in utts],
        })
        print(f"{k}: {w['window_id']} ({w['split']}, {w['method']}): {len(utts)} utterances, {len(products)} products, {len(pins)} pins")
    (out / "windows.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    for t in tasks:
        (out / f"w{t['window']}.txt").write_text(window_text(t), encoding="utf-8")


def window_text(t: dict) -> str:
    """The compact view of a window that a proposer reads (about a quarter of the JSON's size)."""
    pins = "; ".join(f"{a}–{b} {code}" for a, b, code in t["pins"]) or "(không có)"
    lines = [f"Cửa sổ {t['window']} | {t['window_id']} | nhóm {t['group']}", "", "Danh mục sản phẩm của phiên:",
             t["catalog_text"], "", f"Thẻ sản phẩm được ghim (giờ trong cửa sổ): {pins}", "",
             "Câu nói (chỉ số | giờ | lời, phiên âm PhoWhisper):"]
    lines += [f"{i} | {u['time']} | {u['text']}" for i, u in enumerate(t["utterances"])]
    return "\n".join(lines) + "\n"


def write_examples(labels_path: Path, windows_path: Path, window: str, out: Path) -> None:
    """Reviewed spans and skips of one pilot window, as the proposers' JSON lines with their utterance."""
    lab = json.loads(labels_path.read_text(encoding="utf-8"))["windows"][window]
    utts = next(w for w in json.loads(windows_path.read_text(encoding="utf-8")) if str(w["window"]) == window)["utterances"]
    by_u: dict[int, list] = {}
    for sp in lab["spans"]:
        by_u.setdefault(sp["u"], []).append({k: sp[k] for k in ("text", "aspect", "risk", "rules", "product", "flags", "why", "refs")})
    skips = {}
    for rng, code in lab["skips"].items():
        a, _, b = rng.partition("-")
        for i in range(int(a), int(b or a) + 1):
            skips[i] = code
    lines = ["# Ví dụ đã duyệt (vòng thử, cửa sổ CH23, guideline v2)", "",
             "Mỗi ví dụ: câu nói, rồi dòng JSON mà người đề xuất ghi cho câu đó.", ""]
    shown_codes, seen, shown = set(), {}, 0
    for i, u in enumerate(utts):
        if i in by_u:  # at most two examples of each kind of decision, to keep the file short
            kinds = {(sp["risk"], tuple(sp["rules"]), sp["aspect"]) for sp in by_u[i]}
            if all(seen.get(k, 0) >= 2 for k in kinds):
                continue
            for k in kinds:
                seen[k] = seen.get(k, 0) + 1
            line = {"u": i, "spans": by_u[i]}
        elif i in skips and skips[i] not in shown_codes:  # one example per skip code
            shown_codes.add(skips[i])
            line = {"u": i, "skip": skips[i]} | ({"note": lab["skip_notes"][str(i)]} if str(i) in lab.get("skip_notes", {}) else {})
        else:
            continue
        lines += [f"Câu {i}: {u['text']}", json.dumps(line, ensure_ascii=False), ""]
        shown += 1
    lines += ["Đoạn sản phẩm của cửa sổ này:", json.dumps({"segments": lab["segments"]}, ensure_ascii=False)]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}: {shown} examples ({len(shown_codes)} of them skips)")


def api(path: str, payload: dict | list | None = None, method: str | None = None) -> dict:
    load_dotenv(".env")
    req = urllib.request.Request(f"{LS_URL}{path}", method=method or ("POST" if payload is not None else "GET"),
                                 data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Authorization": f"Token {os.environ['LABEL_STUDIO_USER_TOKEN']}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = resp.read()
    return json.loads(body) if body else {}


def push(tasks_path: Path, title: str, config: Path) -> None:
    project = api("/api/projects", {"title": title, "label_config": config.read_text(encoding="utf-8")})
    api("/api/storages/localfiles", {"project": project["id"], "title": "labeling audio",
                                     "path": "/label-studio/files/labeling", "use_blob_urls": False})
    tasks = [json.loads(line) for line in tasks_path.open(encoding="utf-8")]
    api(f"/api/projects/{project['id']}/import", tasks)
    print(f"project {project['id']} '{title}': {len(tasks)} tasks -> {LS_URL}/projects/{project['id']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("windows")
    w.add_argument("sessions", nargs="+", type=Path)
    w.add_argument("--per-session", type=int, default=2, choices=[1, 2])
    w.add_argument("--source", choices=["zipformer", "phowhisper"], default="phowhisper")
    w.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("batch")
    b.add_argument("--windows", type=Path, default=Path("dataset/windows.json"))
    b.add_argument("--split", choices=["train", "dev", "test"])
    b.add_argument("--ids", nargs="*", default=[], help="window ids (default: --first/--count within --split)")
    b.add_argument("--first", type=int, default=0)
    b.add_argument("--count", type=int, default=4)
    b.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("examples")
    e.add_argument("--labels", type=Path, default=Path("data/labeling/pilot/claude_labels.json"))
    e.add_argument("--windows", type=Path, default=Path("data/labeling/pilot/windows.json"))
    e.add_argument("--window", default="1", help="a train window of the pilot (CH23)")
    e.add_argument("--out", type=Path, default=LABELING / "examples_v2.md")
    p = sub.add_parser("push")
    p.add_argument("tasks", type=Path)
    p.add_argument("--title", required=True)
    p.add_argument("--config", type=Path, default=Path("infra/label-studio/windows.xml"))
    args = ap.parse_args()
    if args.cmd == "windows":
        tasks = build_windows(args.sessions, args.per_session, args.source)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks), encoding="utf-8")
    elif args.cmd == "batch":
        chosen = json.loads(args.windows.read_text(encoding="utf-8"))["windows"]
        if args.ids:
            chosen = [w for w in chosen if w["window_id"] in set(args.ids)]
        else:
            chosen = [w for w in chosen if w["split"] == args.split][args.first:args.first + args.count]
        build_batch(chosen, args.out)
    elif args.cmd == "examples":
        write_examples(args.labels, args.windows, args.window, args.out)
    else:
        push(args.tasks, args.title, args.config)


if __name__ == "__main__":
    main()
