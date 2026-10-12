"""Build Label Studio tasks for layers A and B (one task = one 10-minute window) and push them.

    uv run python scripts/labeling.py windows /mnt/d/liveclaim/sessions/CH40_... [...] \
        --per-session 1 --source zipformer --out data/labeling/pilot.jsonl
    uv run python scripts/labeling.py push data/labeling/pilot.jsonl --title "ViLiveClaim A+B pilot"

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
    p = sub.add_parser("push")
    p.add_argument("tasks", type=Path)
    p.add_argument("--title", required=True)
    p.add_argument("--config", type=Path, default=Path("infra/label-studio/windows.xml"))
    args = ap.parse_args()
    if args.cmd == "windows":
        tasks = build_windows(args.sessions, args.per_session, args.source)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks), encoding="utf-8")
    else:
        push(args.tasks, args.title, args.config)


if __name__ == "__main__":
    main()
