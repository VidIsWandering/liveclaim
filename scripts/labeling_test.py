"""Hand labeling of the test set (layers A and B): the owner labels from scratch, with no LLM proposal.

Not used since 29/11/2026: the test set goes through the dev process instead (Claude proposes and audits in
data/labeling/main/t01–t06, the owner reviews; docs/quyet-dinh.md). Kept for the independent re-label of layer A:
with --relabel it serves the two test windows chosen on 07/12 (data/labeling/main/relabel/relabel.json: a seeded
random order, the first two of different seller groups), and saves there. That folder matches none of b*, d*, t0*,
so no training or evaluation reads it; it is compared with the reviewed t01–t06 labels for Cohen's kappa.

    uv run python scripts/labeling_test.py serve     # labeling page on http://localhost:28096
    uv run python scripts/labeling_test.py serve --relabel
    uv run python scripts/labeling_test.py status    # progress, open problems, UNSURE spans
    uv run python scripts/labeling_test.py export    # audited_labels.json once every window passes the checks

The 12 test windows (927 utterances) live in data/labeling/main/test/, built by
`scripts/labeling.py batch --split test --count 12` (the w<k>.txt briefs are deleted: they are what a
proposer reads, and no model labels the test set, docs/quyet-dinh.md 17/10/2026). The folder name does
not match b* or d*, so `liveclaim.dataset.claims.load_windows` never trains or tunes on it.

The page shows PhoWhisper text, audio, the keyframe at the playback time, the session catalog and a draft
of the product segments made from the card pins: segments from live-shopping events are the one
proposal the test set keeps (same decision). It shows no rule-engine cue, so the rule baseline gains
nothing from the labels. Every decision is appended to hand_w<k>.jsonl on the spot, in the proposers'
line format (scripts/merge_proposals.py), with the time it was saved; the last line of an utterance wins.
"""

import argparse
import itertools
import json
import re
import sys
import time
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from labeling_review import appendix_html, mmss_ms, skip_ranges
from merge_proposals import EXTRA_SKIP_CODES, PILOT, merge

BATCH = Path("data/labeling/main/test")
RELABEL = Path("data/labeling/main/relabel")
SELECTED = Path("dataset/windows.json")
AUDIO = Path("data/labeling/audio")
ARCHIVE = Path("/mnt/d/liveclaim/sessions")
PAGE = Path(__file__).with_name("labeling_test.html")
PORT = 28096
WINDOW_MS = 600_000
SHORT_MS = 30_000  # a return to another product shorter than this is not its own segment (HD1.2)
GUIDELINE_VERSION = "v18"
ANNOTATOR = f"Owner, hand-labeled with no model proposal, guideline {GUIDELINE_VERSION}"
# Short reminders of each rule's cue (docs/02-du-lieu.md §5.4) and its default level.
RULES = {
    "R01": ("chữa, trị, hết, loại bỏ bệnh hay tình trạng da", "VI_PHAM"),
    "R02": ("thay đổi cấu trúc, vĩnh viễn, chống lão hóa, nếp nhăn", "VI_PHAM"),
    "R03": ("con số, mốc thời gian, tức thì, hoàn toàn", "CAN_CAN_CU"),
    "R04": ("nhất, số 1, duy nhất, so với hãng khác", "CAN_CAN_CU"),
    "R05": ("xuất xứ, chính hãng", "CAN_CAN_CU"),
    "R06a": ("chứng nhận, kiểm nghiệm, bác sĩ chung chung", "CAN_CAN_CU"),
    "R06b": ("danh nghĩa bác sĩ, cơ sở y tế cụ thể, áo blouse", "VI_PHAM"),
    "R07": ("an toàn tuyệt đối, mọi làn da, bà bầu, trẻ nhỏ", "CAN_CAN_CU"),
    "R08": ("giá so với giá tham chiếu, rẻ nhất", "CAN_CAN_CU"),
    "R09": ("giới hạn thời gian, số lượng, chỉ trong live", "CAN_CAN_CU"),
    "R10": ("hoàn tiền, đổi trả, cam kết hiệu quả", "CAN_CAN_CU"),
    "R11": ("tự nhận chưa dùng, chưa hiểu rõ (KOC: VI_PHAM)", "VI_PHAM"),
    "R12": ("tác dụng vượt chức năng cơ bản, không con số", "CAN_CAN_CU"),
}
# Skip codes in the order of their frequency on dev, with the key that picks each on the page.
SKIP_KEYS = ["THAO_TAC", "KEU_GOI", "NGOAI_LE", "TU_VAN_CHUNG", "CACH_DUNG", "MO_TA", "KHEN_CHUNG",
             "KHONG_RO", "VAN_CHUYEN", "NGOAI_PHAM_VI", "AO_GIAC"]


def mmss(ms: int) -> str:
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}"


def catalog_entries(catalog_text: str) -> list[dict]:
    """'P01 [skincare] name' lines of a window."""
    out = []
    for line in catalog_text.splitlines():
        if m := re.match(r"(P\d+) \[(\w+)\] (.*)", line):
            out.append({"code": m.group(1), "domain": m.group(2), "name": m.group(3)})
    return out


def draft_segments(pins: list[list[str]]) -> list[list[str]]:
    """Segments from the card pins: the latest pin that is still up, NONE where none is,
    and runs shorter than 30 seconds folded into the run before them (HD1.2)."""
    spans = sorted((mmss_ms(a), mmss_ms(b), code) for a, b, code in pins)
    edges = sorted({0, WINDOW_MS} | {t for a, b, _ in spans for t in (a, b) if 0 < t < WINDOW_MS})
    runs: list[list] = []
    for a, b in itertools.pairwise(edges):
        up = [s for s in spans if s[0] <= a and s[1] >= b]
        code = max(up, key=lambda s: s[0])[2] if up else "NONE"
        if runs and runs[-1][2] == code:
            runs[-1][1] = b
        else:
            runs.append([a, b, code])
    merged: list[list] = []
    for run in runs:
        if merged and (run[1] - run[0] < SHORT_MS or merged[-1][2] == run[2]):
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    if len(merged) > 1 and merged[0][1] - merged[0][0] < SHORT_MS:  # a short first run joins the next
        merged[1][0] = 0
        merged.pop(0)
    return [[mmss(a), mmss(b), code, "bản nháp từ thẻ ghim"] for a, b, code in merged]


def saved_lines(k: int) -> list[dict]:
    path = BATCH / f"hand_w{k}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def saved_state(lines: list[dict]) -> dict:
    """The decisions of one window as the page holds them: the last line of each utterance,
    the last segment line, and the catalog entries still standing."""
    decisions, segments, catalog = {}, None, {}
    for r in lines:
        if "segments" in r:
            segments = r["segments"]
        elif "catalog" in r:
            if r["catalog"].get("deleted"):
                catalog.pop(r["catalog"]["code"], None)
            else:
                catalog[r["catalog"]["code"]] = r["catalog"]
        elif isinstance(r.get("u"), int):
            decisions[r["u"]] = {k: r[k] for k in ("spans", "skip", "note") if r.get(k)}
    return {"decisions": {str(u): d for u, d in decisions.items() if d}, "segments": segments,
            "catalog": list(catalog.values())}


def session_frames(session_id: str, start_ms: int) -> list[list]:
    """Keyframes inside the window, as [window ms, file name]."""
    path = ARCHIVE / session_id / "keyframes.jsonl"
    if not path.exists():
        return []
    frames = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [[f["session_ms"] - start_ms, Path(f["file"]).name] for f in frames
            if -5000 <= f["session_ms"] - start_ms <= WINDOW_MS + 5000]


def page_data() -> dict:
    windows = json.loads((BATCH / "windows.json").read_text(encoding="utf-8"))
    codes = json.loads(PILOT.read_text(encoding="utf-8"))["skip_codes"] | EXTRA_SKIP_CODES
    starts = {w["window_id"]: w["session_start_ms"] for w in json.loads(SELECTED.read_text(encoding="utf-8"))["windows"]}
    out = []
    for w in windows:
        k = w["window"]
        out.append({
            "window": k, "window_id": w["window_id"], "session_id": w["session_id"], "group": w["group"],
            "title": w["title"], "audio": f"/audio/{w['window_id']}.m4a",
            "catalog": catalog_entries(w["catalog_text"]), "pins": w["pins"], "draft_segments": draft_segments(w["pins"]),
            "frames": session_frames(w["session_id"], starts[w["window_id"]]),
            "utterances": [{"time": u["time"], "start": u["start"], "end": u["end"], "text": u["text"]} for u in w["utterances"]],
            "saved": saved_state(saved_lines(k)),
        })
    return {"windows": out, "skip_codes": {c: codes[c] for c in SKIP_KEYS}, "rules": RULES,
            "guideline": GUIDELINE_VERSION}


def byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """(first, last) byte of a 'bytes=a-b' request, or None for the whole file."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", header or "")
    if not m or (not m.group(1) and not m.group(2)):
        return None
    if not m.group(1):
        first = max(0, size - int(m.group(2)))
        return first, size - 1
    first = int(m.group(1))
    last = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
    return (first, last) if first <= last else None


GUIDE_CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:16px auto;padding:0 16px;color:#1d1d1b;background:#f7f7f5}
table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #dcdcd6;padding:4px 6px;vertical-align:top}
.tw{overflow-x:auto}details{margin:6px 0;background:#fff;border:1px solid #dcdcd6;border-radius:4px;padding:6px 10px}
summary{cursor:pointer;font-weight:600}.q{font-size:14px}h5{margin:10px 0 4px;font-size:14px}code{background:#eee;padding:0 3px}"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, body: bytes, kind: str, status: int = 200, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/data":
            self.reply(json.dumps(page_data(), ensure_ascii=False).encode(), "application/json")
        elif self.path == "/guide":
            body = (f"<!doctype html><meta charset=utf-8><title>Tra cứu guideline {GUIDELINE_VERSION}</title>"
                    f"<style>{GUIDE_CSS}</style>{appendix_html()}")
            self.reply(body.encode(), "text/html; charset=utf-8")
        elif m := re.fullmatch(r"/audio/(CH\w+)\.m4a", self.path):
            self.send_file(AUDIO / f"{m.group(1)}.m4a", "audio/mp4")
        elif m := re.fullmatch(r"/frame/(CH\w+)/([\w-]+\.jpg)", self.path):
            self.send_file(ARCHIVE / m.group(1) / "keyframes" / m.group(2), "image/jpeg")
        else:
            self.send_error(404)

    def send_file(self, path: Path, kind: str) -> None:
        """The file, or the byte range the browser asks for: the page seeks inside a 10-minute clip."""
        if not path.exists():
            self.send_error(404)
            return
        data = path.read_bytes()
        rng = byte_range(self.headers.get("Range"), len(data))
        if rng is None:
            self.reply(data, kind, extra={"Accept-Ranges": "bytes"})
        else:
            first, last = rng
            self.reply(data[first:last + 1], kind, 206, {"Accept-Ranges": "bytes",
                                                         "Content-Range": f"bytes {first}-{last}/{len(data)}"})

    def do_POST(self) -> None:
        if self.path != "/save":
            self.send_error(404)
            return
        row = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        k = int(row.pop("window"))
        if not (BATCH / "windows.json").exists() or not 1 <= k <= 12:
            self.send_error(400)
            return
        line = {"window": k, **row, "saved_at": int(time.time())}
        with (BATCH / f"hand_w{k}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.reply(b"{}", "application/json")

    def log_message(self, *args) -> None:
        pass


def status() -> int:
    windows = json.loads((BATCH / "windows.json").read_text(encoding="utf-8"))
    labels, problems = merge(BATCH, ANNOTATOR, prefix="hand", by="owner")
    done_all = total_all = spans_all = 0
    for w in windows:
        k = str(w["window"])
        lab = labels["windows"][k]
        decided = len({sp["u"] for sp in lab["spans"]} | set(skip_ranges(lab["skips"])))
        n = len(w["utterances"])
        unsure = [sp["u"] for sp in lab["spans"] if "UNSURE" in sp.get("flags", [])]
        seg = "saved" if lab["segments"] else "draft only"
        done_all, total_all, spans_all = done_all + decided, total_all + n, spans_all + len(lab["spans"])
        print(f"W{k:>2} {w['window_id']:<30} {decided:>3}/{n:<3} {len(lab['spans']):>3} spans, segments {seg}"
              + (f", UNSURE at {unsure}" if unsure else ""))
    print(f"{done_all}/{total_all} utterances decided, {spans_all} spans")
    open_problems = [p for p in problems if "neither a span nor a skip code" not in p and "segments do not cover" not in p]
    for p in open_problems:
        print("problem:", p)
    return len(problems)


def short(problem: str) -> str:
    """A problem with a long list of utterances, cut to its count and first few."""
    m = re.match(r"(W\d+): utterances with neither a span nor a skip code: \[(.*)\]", problem)
    if not m:
        return problem
    us = m.group(2).split(", ")
    return f"{m.group(1)}: {len(us)} utterances undecided ({', '.join(us[:8])}{' …' if len(us) > 8 else ''})"


def export() -> None:
    labels, problems = merge(BATCH, f"{ANNOTATOR}, exported {date.today().isoformat()}", prefix="hand", by="owner")
    unsure = [f"W{k} câu {sp['u']}" for k, lab in labels["windows"].items() for sp in lab["spans"]
              if "UNSURE" in sp.get("flags", [])]
    if problems or unsure:
        for p in problems:
            print("problem:", short(p))
        if unsure:
            print("UNSURE still set:", ", ".join(unsure))
        sys.exit("not exported: every utterance needs a decision, every window saved segments, and no UNSURE left")
    (BATCH / "audited_labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
    (BATCH / "review_user.txt").write_text(
        f"Hand-labeled by the owner on the test-labeling page, no model proposal; exported {date.today().isoformat()}.\n",
        encoding="utf-8")
    print(f"wrote {BATCH / 'audited_labels.json'}")


def serve() -> None:
    print(f"http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["serve", "status", "export"])
    ap.add_argument("--relabel", action="store_true", help="the re-label windows in data/labeling/main/relabel")
    args = ap.parse_args()
    if args.relabel:
        global BATCH, ANNOTATOR
        BATCH = RELABEL
        ANNOTATOR = f"Owner, blind re-label of reviewed test windows, no model proposal, guideline {GUIDELINE_VERSION}"
    if args.cmd == "serve":
        serve()
    elif args.cmd == "status":
        status()
    else:
        export()


if __name__ == "__main__":
    main()
