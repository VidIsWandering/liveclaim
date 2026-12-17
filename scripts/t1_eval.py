"""T1 on layer D (docs/models.md T1): WER, CER and name recall of PhoWhisper-large and Zipformer configurations
against the hand-corrected transcripts.

Reference (guideline §4): the last saved line of each sampled utterance in data/labeling/layer_d/corrections.jsonl;
utterances marked unclear are left out. <e>…</e> marks a name; a name ending in "?" was written as heard and is
left out of name recall, though its words still count in WER. [?] is a wildcard: the ASR words that fall in it
cost nothing. Text is normalized as in scripts/asr_wer.py (NFC, lower case, punctuation removed); CER counts
characters without spaces. Numbers are compared as spoken (0–99 in words, "B3" as "b ba"). A name is recalled when some run of hypothesis words spells it, spaces aside.

Splits: train segments 1–2 (30 utterances) pick the hotwords score; test segments 7–12 (120) are reported.
Hotwords come from the session's full catalog, as the ASR service reads it. The reference was edited from
PhoWhisper's text, so PhoWhisper's numbers lean optimistic. Intervals are a paired bootstrap over utterances.

    uv run python scripts/t1_eval.py decode     # Zipformer configurations, cached in data/labeling/layer_d/hyp/
    uv run python scripts/t1_eval.py score [--baseline 70kh_beam] [--corrections FILE]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import unicodedata
from pathlib import Path

import soundfile as sf
from asr_wer import normalize
from layer_d import CATALOGS, SELECTION, TRANSCRIPTS, WORK, saved_edits

from liveclaim.services.asr import load_recognizer
from liveclaim.services.hotwords import catalog_hotwords

HYP = WORK / "hyp"
MODELS = {"30m": Path("models/asr/sherpa-onnx-zipformer-vi-30M-int8-2026-02-09"),
          "70kh": Path("models/asr/sherpa-onnx-zipformer-vi-int8-2025-04-20")}
SCORES = (1.0, 2.0, 3.0, 4.0)
THREADS = 4
BATCH = 16
MARK = "wildcardmark"
SEED = 363
RESAMPLES = 2000


def configs() -> dict[str, tuple[str, str, float]]:
    """Name -> (model, decoding method, hotwords score; 0 means no hotwords)."""
    out = {}
    for m in MODELS:
        out[f"{m}_greedy"] = (m, "greedy_search", 0.0)
        out[f"{m}_beam"] = (m, "modified_beam_search", 0.0)
        for s in SCORES:
            out[f"{m}_hw{s:g}"] = (m, "modified_beam_search", s)
    return out


def sample() -> list[dict]:
    """The corrected utterances: id, session, split, group."""
    out = []
    for seg in json.loads(SELECTION.read_text(encoding="utf-8"))["segments"]:
        for u in seg.get("sample", []):
            out.append({"id": u, "session": seg["session_id"], "split": seg["split"], "group": seg["group"]})
    return out


UNITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def spoken(n: int) -> str:
    """0–99 as said in Vietnamese (21 "hai mươi mốt", 15 "mười lăm"); larger numbers digit by digit."""
    if n < 10:
        return UNITS[n]
    if n >= 100:
        return " ".join(UNITS[int(d)] for d in str(n))
    tens, unit = divmod(n, 10)
    head = "mười" if tens == 1 else f"{UNITS[tens]} mươi"
    tail = {0: "", 1: "mốt" if tens > 1 else "một", 5: "lăm"}.get(unit, UNITS[unit])
    return f"{head} {tail}".strip()


def words(text: str) -> list[str]:
    """Normalized words with numbers spoken, as guideline §4 writes them ("Vita 10" and "vita mười" agree,
    "B3" becomes "b ba"), so a name with digits is not lost to spelling alone."""
    text = re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", unicodedata.normalize("NFC", text))
    return [part for w in normalize(text) for part in (spoken(int(w)).split() if w.isascii() and w.isdigit() else [w])]


def ref_tokens(text: str) -> tuple[list[str | None], list[list[str]]]:
    """Normalized words of a reference (None for each [?]) and its confirmed names as word lists."""
    text = unicodedata.normalize("NFC", text).replace("[chồng tiếng]", " ")
    names = [n for n in re.findall(r"<e>(.*?)</e>", text) if not n.rstrip().endswith("?") and "[?]" not in n]
    plain = re.sub(r"</?e>", " ", text).replace("[?]", f" {MARK} ")
    return [None if w == MARK else w for w in words(plain)], [words(n) for n in names if words(n)]


def distance(ref: list, hyp: list) -> int:
    """Levenshtein distance where a None in ref matches any run of hyp items, including none, at no cost."""
    prev = list(range(len(hyp) + 1))
    for r in ref:
        if r is None:
            cur = prev[:]
            for j in range(1, len(hyp) + 1):
                cur[j] = min(cur[j], cur[j - 1])
        else:
            cur = [prev[0] + 1] + [0] * len(hyp)
            for j, h in enumerate(hyp, 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def chars(words: list[str | None]) -> list[str | None]:
    out: list[str | None] = []
    for w in words:
        out.extend([None] if w is None else w)
    return out


def found(name: list[str], hyp: list[str]) -> bool:
    """True when some run of hyp words spells the name, spaces aside ("la roche posay" and "laroche posay")."""
    target = "".join(name)
    for i in range(len(hyp)):
        joined = ""
        for w in hyp[i:]:
            joined += w
            if joined == target:
                return True
            if len(joined) >= len(target):
                break
    return False


def score_one(ref: str, hyp: str) -> tuple[int, int, int, int, int, int]:
    """(word errors, reference words, char errors, reference chars, names recalled, names)."""
    tokens, names = ref_tokens(ref)
    h = words(hyp)
    rc, hc = chars(tokens), chars(h)
    return (distance(tokens, h), sum(w is not None for w in tokens), distance(rc, hc), sum(c is not None for c in rc),
            sum(found(n, h) for n in names), len(names))


def rates(rows: list[tuple]) -> tuple[float, float, float | None]:
    s = [sum(col) for col in zip(*rows, strict=True)] if rows else [0] * 6
    return s[0] / max(s[1], 1), s[2] / max(s[3], 1), (s[4] / s[5] if s[5] else None)


def bootstrap(per_config: dict[str, list[tuple]], baseline: str | None) -> dict[str, dict]:
    """95% interval of each WER and, against the baseline, of the WER difference, resampling utterances in pairs."""
    rng = random.Random(SEED)
    n = len(next(iter(per_config.values())))
    wers: dict[str, list[float]] = {c: [] for c in per_config}
    diffs: dict[str, list[float]] = {c: [] for c in per_config}
    for _ in range(RESAMPLES):
        idx = [rng.randrange(n) for _ in range(n)]
        base = rates([per_config[baseline][i] for i in idx])[0] if baseline in per_config else None
        for c, rows in per_config.items():
            w = rates([rows[i] for i in idx])[0]
            wers[c].append(w)
            if base is not None:
                diffs[c].append(w - base)

    def ci(xs: list[float]) -> tuple[float, float]:
        xs = sorted(xs)
        return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]

    return {c: {"wer": ci(wers[c]), "diff": ci(diffs[c]) if diffs[c] else None,
                "better": sum(d < 0 for d in diffs[c]) / RESAMPLES if diffs[c] else None} for c in per_config}


def session_hotwords(sessions: set[str]) -> dict[str, list[str]]:
    """The hotwords the ASR service builds for each session, from its full catalog."""
    return {sid: catalog_hotwords(json.loads((CATALOGS / f"{sid}.json").read_text(encoding="utf-8")))
            for sid in sessions}


def decode() -> None:
    utts = sample()
    hotwords = {sid: "/".join(words) for sid, words in session_hotwords({u["session"] for u in utts}).items()}
    audio = {u["id"]: sf.read(str(WORK / "audio" / f"{u['id']}.flac"), dtype="float32")[0] for u in utts}
    audio_s = sum(len(a) for a in audio.values()) / 16000
    HYP.mkdir(exist_ok=True)
    timing_path = HYP / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    for name, (model, method, score) in configs().items():
        if method == "greedy_search":
            recognizer = greedy_recognizer(MODELS[model])
        else:
            recognizer = load_recognizer(MODELS[model], THREADS, score or 1.0)
        rows, spent = [], 0.0
        for i in range(0, len(utts), BATCH):
            batch = utts[i:i + BATCH]
            streams = []
            for u in batch:
                words = hotwords[u["session"]] if score else ""
                stream = recognizer.create_stream(words) if words else recognizer.create_stream()
                stream.accept_waveform(16000, audio[u["id"]])
                streams.append(stream)
            started = time.perf_counter()
            recognizer.decode_streams(streams)
            spent += time.perf_counter() - started
            rows += [{"utterance_id": u["id"], "text": s.result.text} for u, s in zip(batch, streams, strict=True)]
        with (HYP / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        timing[name] = {"audio_s": round(audio_s, 1), "decode_s": round(spent, 2), "threads": THREADS}
        print(f"{name}: {len(rows)} utterances, real-time factor {spent / audio_s:.3f}", flush=True)
    timing_path.write_text(json.dumps(timing, indent=1), encoding="utf-8")


def greedy_recognizer(model_dir: Path):
    import sherpa_onnx

    def pick(prefix: str) -> str:
        files = sorted(model_dir.glob(f"{prefix}*.int8.onnx")) or sorted(model_dir.glob(f"{prefix}*.onnx"))
        return str(files[0])

    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=pick("encoder"), decoder=pick("decoder"), joiner=pick("joiner"), tokens=str(model_dir / "tokens.txt"),
        num_threads=THREADS, sample_rate=16000, feature_dim=80, decoding_method="greedy_search")


def hypotheses() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {"phowhisper": {}}
    for sid in {u["session"] for u in sample()}:
        for line in (TRANSCRIPTS / f"{sid}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            out["phowhisper"][r["utterance_id"]] = r["text"]
    for name in configs():
        path = HYP / f"{name}.jsonl"
        if path.exists():
            out[name] = {r["utterance_id"]: r["text"] for r in map(json.loads, path.open(encoding="utf-8"))}
    return out


def report(corrections: Path, baseline: str, show_names: bool) -> None:
    edits = saved_edits(corrections)
    utts = [u for u in sample() if u["id"] in edits and edits[u["id"]].get("done") and not edits[u["id"]].get("unclear")]
    hyps = hypotheses()
    timing_path = HYP / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    vocab = {sid: set(words(" ".join(hw))) for sid, hw in session_hotwords({u["session"] for u in utts}).items()}
    for split in ("train", "test"):
        part = [u for u in utts if u["split"] == split]
        per = {c: [score_one(edits[u["id"]]["text"], h.get(u["id"], "")) for u in part] for c, h in hyps.items()}
        boot = bootstrap(per, baseline)
        names = [(u, n) for u in part for n in ref_tokens(edits[u["id"]]["text"])[1]]
        covered = sum(all(w in vocab[u["session"]] for w in n) for u, n in names)
        print(f"\n{split}: {len(part)} utterances, {len(names)} confirmed names ({covered} spelled entirely by the"
              f" session's hotwords); difference against {baseline}")
        print(f"{'configuration':16} {'WER':>6} {'95% interval':>14} {'CER':>6} {'names':>6} {'RTF':>6}"
              f" {'ΔWER':>7} {'95% interval':>16} {'P(better)':>9}")
        for c, rows in per.items():
            wer, cer, recall = rates(rows)
            b = boot[c]
            t = timing.get(c)
            rtf = f"{t['decode_s'] / t['audio_s']:.3f}" if t else "-"
            diff = "" if b["diff"] is None or c == baseline else (
                f" {wer - rates(per[baseline])[0]:+7.3f} [{b['diff'][0]:+.3f}, {b['diff'][1]:+.3f}] {b['better']:9.2f}")
            rec = f"{recall:.2f}" if recall is not None else "-"
            print(f"{c:16} {wer:6.3f} [{b['wer'][0]:.3f}, {b['wer'][1]:.3f}] {cer:6.3f} {rec:>6} {rtf:>6}{diff}")
        if show_names:
            for u, n in names:
                hits = [c for c, h in hyps.items() if found(n, words(h.get(u["id"], "")))]
                hot = "hotwords" if all(w in vocab[u["session"]] for w in n) else "-"
                print(f"  {' '.join(n):20} {u['id'].split('_')[0]:6} {hot:8} found by: {', '.join(hits) or 'none'}")
        if split == "test":
            groups = sorted({u["group"] for u in part})
            print("\nWER by channel group (test): " + ", ".join(f"{g} {sum(u['group'] == g for u in part)} utterances"
                                                               for g in groups))
            for c, rows in per.items():
                cells = [rates([r for r, u in zip(rows, part, strict=True) if u["group"] == g])[0] for g in groups]
                print(f"{c:16} " + " ".join(f"{g} {w:.3f}" for g, w in zip(groups, cells, strict=True)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["decode", "score"])
    ap.add_argument("--corrections", type=Path, default=WORK / "corrections.jsonl")
    ap.add_argument("--baseline", default="70kh_beam")
    ap.add_argument("--names", action="store_true", help="list each confirmed name and the configurations that got it")
    args = ap.parse_args()
    if args.command == "decode":
        decode()
    else:
        report(args.corrections, args.baseline, args.names)


if __name__ == "__main__":
    main()
