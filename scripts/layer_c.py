"""Layer C (docs/02-du-lieu.md §5.6): viewer comments, labeled with an intent and the product they mention.

    uv run python scripts/layer_c.py sample [--extra train=1600 dev=270 test=410]
    uv run python scripts/layer_c.py brief train 1    # data/labeling/layer_c/train_01.txt: one proposal run
    uv run python scripts/layer_c.py check train 1    # validate proposals_train_01.jsonl
    uv run python scripts/layer_c.py audit-brief dev 1    # audit_dev_01.txt: comments the owner reviews, with the proposal
    uv run python scripts/layer_c.py audit-check dev 1    # validate audit_dev_01.jsonl
    uv run python scripts/layer_c.py serve            # labeling and review page on http://localhost:28098
    uv run python scripts/layer_c.py --relabel brief test 1   # the 10% re-label of test (docs/02-du-lieu.md §5.8
    uv run python scripts/layer_c.py --relabel serve          # step 5); every command takes --relabel
    uv run python scripts/layer_c.py status

`sample` first collapses repeats: a comment with the same text (case, spaces and punctuation aside) within 2 minutes
after a kept one is its copy and takes its label, since viewers answer a seller's call by typing the same keyword many
times ("0đ" 48 times in one window) and the meaning of a keyword changes with the call. It then takes up to 50
comments from each labeled window (evenly over its time), and with `--extra` more comments from the rest of the same
split's sessions, evenly over time and spread over channels, so that a few busy channels do not make up the set. Each
item lists its `copies`. Comment ids are `<session_id>:<line of events.jsonl.gz>`, the ids the replay gives `lc.comment`,
so the streaming T5 can be scored on them. Train and dev get a proposal from Claude Haiku that the owner reviews; test
(decided 06/12/2026, as layers A and B on 29/11) gets one from Claude Sonnet, then Claude Opus audits all of it and the
owner reviews all of it, with guideline v18 frozen (docs/02-du-lieu.md §5.8). Every save on the page is appended to
`labels.jsonl`; the last line of a comment wins.

The owner reviews all of dev but only a fixed 20% of train (decided 24/11/2026): that sample measures how often Haiku
is wrong, and the other train proposals stay as silver labels until the measured error says they need a review.
`status` prints the sample's agreement with a 95% interval. Before the owner reviews, Claude Opus audits the comments the
owner will see (dev and the train sample, decided 24/11/2026): the page then shows Claude's label, with Haiku's beside
it where they differ. The sample's error rate is still Haiku's, since the owner's label is compared to Haiku's.

With --relabel every command works on a fixed 10% of test comments (drawn by a hash of the id, like the train sample)
in relabel/, and the labeling process runs again there from the start (decided 07/12/2026): a new Sonnet proposal, a
new Opus audit and the owner's review, none of them shown the earlier labels. Nothing outside relabel/ is read for
proposals, audits or saved labels, and no training or evaluation reads relabel/; scripts/agreement.py compares the two.
"""

import argparse
import bisect
import gzip
import hashlib
import json
import math
import re
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from liveclaim.collector.comments import CommentFilter
from liveclaim.t5 import mask_mentions

ARCHIVE = Path("/mnt/d/liveclaim/sessions")
REGISTRY = Path("dataset/windows.json")
SPLIT = Path("dataset/split.json")
CATALOGS = Path("data/derived/catalog")
TRANSCRIPTS = Path("data/transcripts/phowhisper")
LABELED = Path("data/labeling/main")
PILOT = Path("data/labeling/pilot")
WORK = Path("data/labeling/layer_c")
ITEMS = WORK / "items.jsonl"
LABELS = WORK / "labels.jsonl"
PAGE = Path(__file__).with_name("layer_c.html")
CHAT = "WebcastChatMessage"
INTENTS = ("HOI_THONG_TIN", "Y_DINH_MUA", "NGHI_NGO_PHAN_ANH", "KHAC")
PER_WINDOW = 50
REPEAT_MS = 120_000
BRIEF_SIZE = 150
PORT = 28098
SAMPLE_SHARE = 0.2
AUDIT_SIZE = 135
PROPOSER = {"train": "Haiku", "dev": "Haiku", "test": "Sonnet"}
RELABEL = WORK / "relabel"
RELABEL_SHARE = 0.1
REDO = False  # --relabel: work in RELABEL on the re-label sample only


def base() -> Path:
    return RELABEL if REDO else WORK


def mmss(ms: int) -> str:
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}"


def comments(session_id: str) -> list[dict]:
    """Every non-empty comment of a session made during the recording (no backlog, no resent copy): id, session
    time, text."""
    started = json.loads((ARCHIVE / session_id / "manifest.json").read_text(encoding="utf-8"))["started_ms"]
    chats = CommentFilter(started)
    out = []
    with gzip.open(ARCHIVE / session_id / "events.jsonl.gz", "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if CHAT not in line:
                continue
            rec = json.loads(line)
            text = ((rec.get("data") or {}).get("content") or "").strip()
            if rec["method"] == CHAT and not chats.skip(rec.get("data") or {}) and text:
                out.append({"id": f"{session_id}:{i}", "t_ms": rec["recv_ms"] - started, "text": text})
    return out


def key(text: str) -> str:
    """What two comments must share to be the same: letters and digits, lower case ("0d", "Od" and "0₫" are "0đ")."""
    t = "".join(ch for ch in unicodedata.normalize("NFC", text).lower().replace("₫", "đ") if ch.isalnum())
    return {"od": "0đ", "0d": "0đ"}.get(t, t) or text


def collapse(cs: list[dict]) -> list[dict]:
    """The time-ordered comments without repeats: a later one with the same key within REPEAT_MS of a kept one is
    listed in that one's `copies`."""
    kept, last = [], {}
    for c in cs:
        anchor = last.get(key(c["text"]))
        if anchor is not None and c["t_ms"] - anchor["t_ms"] < REPEAT_MS:
            anchor["copies"].append(c["id"])
            continue
        c = {**c, "copies": []}
        last[key(c["text"])] = c
        kept.append(c)
    return kept


def evenly(items: list, k: int) -> list:
    """k items spread evenly over a time-ordered list (all of them when there are no more than k)."""
    if len(items) <= k:
        return list(items)
    return [items[int((j + 0.5) * len(items) / k)] for j in range(k)]


def sample(extra: dict[str, int]) -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    channels = {c["code"]: c for c in split["channels"]}
    window_ms = registry["window_ms"]
    rows, taken = [], set()
    for w in registry["windows"]:
        inside = [c for c in comments(w["session_id"])
                  if w["session_start_ms"] <= c["t_ms"] < w["session_start_ms"] + window_ms]
        taken.update(c["id"] for c in inside)  # also the comments the cap leaves out: extra comments come from outside
        for c in evenly(collapse(inside), PER_WINDOW):
            rows.append({**c, "split": w["split"], "channel": w["channel"], "group": w["group"],
                         "session_id": w["session_id"], "window_id": w["window_id"]})
    for fold, target in extra.items():
        pools = {}
        for code, ch in sorted(channels.items()):
            if ch.get("split") == fold:
                pools[code] = [c | {"session_id": sid} for sid in ch["sessions"] if (ARCHIVE / sid).exists()
                               for c in collapse([x for x in comments(sid) if x["id"] not in taken])]
        quota = {code: 0 for code in pools}
        left = target
        while left > 0:  # water-filling: equal shares, the share of a channel short of comments goes to the rest
            open_ = [code for code in pools if quota[code] < len(pools[code])]
            if not open_:
                break
            share = max(1, left // len(open_))
            for code in open_:
                add = min(share, len(pools[code]) - quota[code], left)
                quota[code] += add
                left -= add
                if left == 0:
                    break
        for code, pool in pools.items():
            for c in evenly(pool, quota[code]):
                rows.append({**c, "split": fold, "channel": code, "group": channels[code]["group"], "window_id": None})
    rows.sort(key=lambda r: (r["split"], r["session_id"], r["t_ms"]))
    WORK.mkdir(parents=True, exist_ok=True)
    with ITEMS.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for fold in ("train", "dev", "test"):
        part = [r for r in rows if r["split"] == fold]
        inside = sum(r["window_id"] is not None for r in part)
        print(f"{fold:5} {len(part):5} comments ({inside} in labeled windows) from "
              f"{len({r['channel'] for r in part})} channels, {sum(len(r['copies']) for r in part)} copies")


def load_items() -> list[dict]:
    items = [json.loads(line) for line in ITEMS.open(encoding="utf-8")]
    if REDO:
        keep = relabel_sample(items)
        items = [r for r in items if r["id"] in keep]
    return items


def train_sample(items: list[dict]) -> set[str]:
    """The fixed 20% of train comments the owner reviews: the first by a hash of the id, so the draw is random,
    repeatable, and unchanged by later edits to other items."""
    train = sorted((r["id"] for r in items if r["split"] == "train"),
                   key=lambda i: hashlib.sha256(f"layer-c-sample:{i}".encode()).hexdigest())
    return set(train[:round(len(train) * SAMPLE_SHARE)])


def relabel_sample(items: list[dict]) -> set[str]:
    """The fixed 10% of test comments the owner labels again, blind (decided 07/12/2026)."""
    test = sorted((r["id"] for r in items if r["split"] == "test"),
                  key=lambda i: hashlib.sha256(f"layer-c-relabel:{i}".encode()).hexdigest())
    return set(test[:round(len(test) * RELABEL_SHARE)])


def train_audit_scope(items: list[dict], props: dict[str, dict]) -> set[str]:
    """The train comments Claude Opus audits: the owner's sample, then (decided 30/11, done 07/12/2026, before any
    model trains on train) the comments outside it that Haiku marked unsure. Nobody reviews the latter after Opus."""
    sample = train_sample(items)
    return sample | {r["id"] for r in items if r["split"] == "train" and r["id"] not in sample
                     and props.get(r["id"], {}).get("unsure")}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval of a proportion k/n."""
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def runs(fold: str) -> list[list[dict]]:
    """The proposal runs of a split. A run whose brief was written keeps the comments of that brief, so sampling
    more comments later never moves a comment to another run or overwrites its proposals; the comments in no brief
    are cut into new runs of about BRIEF_SIZE, never splitting a session."""
    items = [r for r in load_items() if r["split"] == fold]
    by_id = {r["id"]: r for r in items}
    out = []
    for path in sorted(base().glob(f"{fold}_[0-9][0-9].txt")):
        ids = re.findall(r"^\[([^\]]+)\] ", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
        out.append([by_id[i] for i in ids if i in by_id])
    briefed = {r["id"] for run in out for r in run}
    rest = [r for r in items if r["id"] not in briefed]
    new: list[list[dict]] = [[]]
    for sid in dict.fromkeys(r["session_id"] for r in rest):
        group = [r for r in rest if r["session_id"] == sid]
        if new[-1] and len(new[-1]) + len(group) > BRIEF_SIZE:
            new.append([])
        new[-1] += group
    return out + [r for r in new if r]


def catalog(session_id: str) -> dict:
    return json.loads((CATALOGS / f"{session_id}.json").read_text(encoding="utf-8"))


def pinned_at(cat: dict, ms: int) -> str | None:
    for p in cat["products"]:
        if any(s <= ms < e for s, e in p["pinned"]):
            return p["code"]
    return None


def speech(session_id: str) -> tuple[list[int], list[str]]:
    """Session end time and text of every transcribed utterance, in time order."""
    ends = {}
    for line in (ARCHIVE / session_id / "utterances.jsonl").open(encoding="utf-8"):
        u = json.loads(line)
        ends[u["utterance_id"]] = u["session_ms"] + u["duration_ms"]
    pairs = sorted((ends[t["utterance_id"]], t["text"].strip())
                   for t in map(json.loads, (TRANSCRIPTS / f"{session_id}.jsonl").open(encoding="utf-8"))
                   if t["utterance_id"] in ends and t["text"].strip())
    return [p[0] for p in pairs], [p[1] for p in pairs]


def seconds(clock: str) -> int:
    m, s = clock.split(":")
    return int(m) * 60 + int(s)


def segments() -> dict[str, list]:
    """Window id -> layer B segments [start ms, end ms, code] in session time, from the reviewed or audited labels
    of train (b*), dev (d*) and test (t*) batches, and the kept pilot window, CH23. Training code never reads t*
    (liveclaim.dataset.claims.load_windows globs b*); here the segments only give context and the T5 stand-in."""
    def spans(w: dict, labels: dict) -> list:
        return [[w["window_start_ms"] + seconds(a) * 1000, w["window_start_ms"] + seconds(b) * 1000, code]
                for a, b, code, *_ in labels[str(w["window"])]["segments"]]
    out = {}
    for batch in sorted(LABELED.glob("[bdt]*")):
        labels = batch / "audited_labels.json"
        if not labels.exists():
            continue
        windows = json.loads((batch / "windows.json").read_text(encoding="utf-8"))
        audited = json.loads(labels.read_text(encoding="utf-8"))["windows"]
        out.update({w["window_id"]: spans(w, audited) for w in windows})
    registry = {(w["session_id"], w["session_start_ms"]): w["window_id"]
                for w in json.loads(REGISTRY.read_text(encoding="utf-8"))["windows"]}
    pilot = PILOT / "windows.json"
    labels = json.loads((PILOT / "claude_labels.json").read_text(encoding="utf-8"))["windows"] if pilot.exists() else {}
    for w in json.loads(pilot.read_text(encoding="utf-8")) if pilot.exists() else []:
        if w["session_id"].startswith("CH23_") and (w["session_id"], w["window_start_ms"]) in registry:
            out[registry[(w["session_id"], w["window_start_ms"])]] = spans(w, labels)
    return out


def brief(fold: str, n: int) -> Path:
    """The text a proposal run reads: per session the catalog, then each comment with what the seller just said."""
    items = runs(fold)[n - 1]
    out = base() / f"{fold}_{n:02d}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(items), encoding="utf-8")
    print(f"{out}: {len(items)} comments from {len({r['session_id'] for r in items})} sessions "
          f"(run {n} of {len(runs(fold))})")
    return out


def audit_runs(fold: str) -> list[list[dict]]:
    """The comments Claude audits (all of dev and test; on train the owner's sample, then Haiku's unsure ones outside
    it), in runs of about AUDIT_SIZE, never splitting a session. Once a run's brief is written, the run keeps its
    comments (those still in the items), as in `runs`."""
    items = load_items()
    by_id = {r["id"]: r for r in items}
    fixed = [[by_id[i] for i in re.findall(r"^\[([^\]]+)\] ", b.read_text(encoding="utf-8"), flags=re.MULTILINE)
              if i in by_id] for b in sorted(base().glob(f"audit_{fold}_[0-9][0-9].txt"))]
    briefed = {r["id"] for run in fixed for r in run}
    keep = train_audit_scope(items, proposals()) if fold == "train" else {r["id"] for r in items if r["split"] == fold}
    chosen = [r for r in items if r["id"] in keep and r["id"] not in briefed]
    if not chosen:
        return fixed
    target = len(chosen) / max(1, math.ceil(len(chosen) / AUDIT_SIZE))  # even runs
    out: list[list[dict]] = [[]]
    for sid in sorted(dict.fromkeys(r["session_id"] for r in chosen)):
        group = sorted((r for r in chosen if r["session_id"] == sid), key=lambda r: r["t_ms"])
        if out[-1] and len(out[-1]) + len(group) / 2 > target:
            out.append([])
        out[-1] += group
    return fixed + [r for r in out if r]


def audit_brief(fold: str, n: int) -> Path:
    """The text an audit run reads: the proposal brief of these comments, each with the proposed label."""
    stale = base() / f"audit_{fold}_{n:02d}.txt"
    if n == 1 and stale.exists() and not (base() / f"audit_{fold}_01.jsonl").exists():
        for old in base().glob(f"audit_{fold}_[0-9][0-9].txt"):  # no run has used them: cut the runs again
            old.unlink()
    items, props = audit_runs(fold)[n - 1], proposals()

    def proposed(r: dict) -> str:
        p = props[r["id"]]
        return (f"\n  ĐỀ XUẤT: {p['intent']} · {p['product']}" + (" · chưa chắc" if p.get("unsure") else "")
                + (f" · {p['why']}" if p.get("why") else ""))
    out = base() / f"audit_{fold}_{n:02d}.txt"
    out.write_text(render(items, proposed), encoding="utf-8")
    print(f"{out}: {len(items)} comments from {len({r['session_id'] for r in items})} sessions "
          f"(run {n} of {len(audit_runs(fold))})")
    return out


def render(items: list[dict], note=lambda r: "") -> str:
    """Per session the catalog, then each comment with the pinned card, the layer B product and the seller's speech."""
    segs = segments()
    lines = []
    for sid in dict.fromkeys(r["session_id"] for r in items):
        cat = catalog(sid)
        ends, texts = speech(sid)
        names = "\n".join(f"{p['code']}: {(p['name'] or '?')[:80]}" for p in cat["products"])
        lines += [f"## Phiên {sid} | nhóm {cat['group']}", "Danh mục:", names, ""]
        for r in (r for r in items if r["session_id"] == sid):
            k = bisect.bisect_right(ends, r["t_ms"])
            said = " / ".join(texts[max(0, k - 2):k])[-400:]
            seg = next((c for a, b, c in segs.get(r["window_id"], []) if a <= r["t_ms"] < b), None)
            ctx = f"ghim {pinned_at(cat, r['t_ms']) or '-'}" + (f" | đoạn {seg}" if seg else "")
            many = f" (gõ lại {len(r['copies'])} lần trong 2 phút)" if r["copies"] else ""
            lines.append(f"[{r['id']}] {mmss(r['t_ms'])} | {ctx}\n  người bán vừa nói: \"{said}\"\n"
                         f"  BÌNH LUẬN: \"{r['text']}\"{many}{note(r)}")
        lines.append("")
    return "\n".join(lines)


def check(fold: str, n: int, audit: bool = False) -> bool:
    items = {r["id"]: r for r in (audit_runs(fold) if audit else runs(fold))[n - 1]}
    codes = {sid: {p["code"] for p in catalog(sid)["products"]} for sid in {r["session_id"] for r in items.values()}}
    path = base() / (f"audit_{fold}_{n:02d}.jsonl" if audit else f"proposals_{fold}_{n:02d}.jsonl")
    seen, problems = set(), []
    for i, line in enumerate(path.open(encoding="utf-8") if path.exists() else [], start=1):
        try:
            p = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"line {i}: not JSON")
            continue
        r = items.get(p.get("id"))
        if r is None and p.get("id") in dropped():
            continue  # a comment dropped from the items after this file was written
        if r is None:
            problems.append(f"line {i}: unknown id {p.get('id')}")
        elif p["id"] in seen:
            problems.append(f"line {i}: {p['id']} twice")
        elif p.get("intent") not in INTENTS:
            problems.append(f"line {i}: intent {p.get('intent')}")
        elif p.get("product") != "NONE" and p.get("product") not in codes[r["session_id"]]:
            problems.append(f"line {i}: product {p.get('product')} not in the catalog of {r['session_id']}")
        seen.add(p.get("id"))
    missing = [k for k in items if k not in seen]
    if missing:
        problems.append(f"{len(missing)} comments without a {'label' if audit else 'proposal'}, first {missing[0]}")
    print("\n".join(problems) if problems else f"OK: {len(items)} comments")
    return not problems


def dropped() -> set[str]:
    """Comments removed from the items after sampling (24/11/2026: TikTok's resent and backlog comments)."""
    return {i for path in WORK.glob("dropped_*.json") for i in json.loads(path.read_text(encoding="utf-8"))}


def proposals() -> dict[str, dict]:
    out = {}
    for path in sorted(base().glob("proposals_*.jsonl")):
        for line in path.open(encoding="utf-8"):
            p = json.loads(line)
            out[p["id"]] = p
    return out


def audits() -> dict[str, dict]:
    out = {}
    for path in sorted(base().glob("audit_*.jsonl")):
        for line in path.open(encoding="utf-8"):
            a = json.loads(line)
            out[a["id"]] = a
    return out


def training_rows() -> list[dict]:
    """Train and dev comments with their reference intent, for the T5 classifier (test stays local: it is scored
    after the owner's review). The reference is the owner's saved label, else Claude's audit, else (train only)
    Haiku's proposal; a comment still unsure after the audit, or unsure and not audited, is left out. Text leaves
    the machine with @mentions masked, next to the seller's last two utterances; no viewer data."""
    items, props, done, checked = load_items(), proposals(), saved(), audits()
    speech_of: dict[str, tuple] = {}
    out = []
    for r in items:
        if r["split"] not in ("train", "dev"):
            continue
        ref, source = done.get(r["id"]), "owner"
        if ref is None and r["split"] == "train":
            ref, source = checked.get(r["id"]), "audit"
            if ref is None:
                ref, source = props.get(r["id"]), "haiku"
        if ref is None or (source != "owner" and ref.get("unsure")):
            continue
        if r["session_id"] not in speech_of:
            speech_of[r["session_id"]] = speech(r["session_id"])
        ends, texts = speech_of[r["session_id"]]
        k = bisect.bisect_right(ends, r["t_ms"])
        out.append({"id": r["id"], "split": r["split"], "text": mask_mentions(r["text"]),
                    "said": mask_mentions(" / ".join(texts[max(0, k - 2):k])[-300:]),
                    "intent": ref["intent"], "source": source, "copies": len(r["copies"])})
    return out


def labels_path() -> Path:
    return RELABEL / "labels.jsonl" if REDO else LABELS


def saved(path: Path | None = None) -> dict[str, dict]:
    path = path or labels_path()
    out = {}
    for line in path.open(encoding="utf-8") if path.exists() else []:
        row = json.loads(line)
        out[row["id"]] = row
    return out


def page_data() -> dict:
    items, props, done, segs, checked = load_items(), proposals(), saved(), segments(), audits()
    sample = train_sample(items)
    sessions = {}
    for r in items:
        if r["session_id"] not in sessions:
            cat = catalog(r["session_id"])
            ends, texts = speech(r["session_id"])
            sessions[r["session_id"]] = {"split": r["split"], "group": r["group"], "cat": cat, "ends": ends,
                                         "texts": texts,
                                         "products": [[p["code"], (p["name"] or "?")[:90]] for p in cat["products"]]}
    rows = []
    for r in items:
        s = sessions[r["session_id"]]
        k = bisect.bisect_right(s["ends"], r["t_ms"])
        p = props.get(r["id"])
        rows.append({"id": r["id"], "split": r["split"], "session": r["session_id"], "time": mmss(r["t_ms"]),
                     "text": r["text"], "copies": len(r["copies"]), "said": s["texts"][max(0, k - 2):k],
                     "pin": pinned_at(s["cat"], r["t_ms"]),
                     "segment": next((c for a, b, c in segs.get(r["window_id"], []) if a <= r["t_ms"] < b), None),
                     "proposal": p and {**{k2: p.get(k2) for k2 in ("intent", "product", "unsure", "why")},
                                        "by": PROPOSER[r["split"]]},
                     "audit": (a := checked.get(r["id"])) and {k2: a.get(k2) for k2 in ("intent", "product", "unsure", "why")},
                     "sample": r["id"] in sample, "saved": done.get(r["id"])})
    return {"intents": INTENTS, "rows": rows, "blind": REDO,
            "sessions": {k: {"split": v["split"], "group": v["group"], "products": v["products"]}
                         for k, v in sessions.items()}}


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
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        row = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if row.get("intent") not in INTENTS:
            self.send_error(400)
            return
        line = {"id": row["id"], "intent": row["intent"], "product": row.get("product") or "NONE",
                "note": row.get("note") or "", "saved_at": int(time.time())}
        if REDO:
            line["by"] = "owner, review of the re-label, guideline v18"
        path = labels_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.reply(b"{}", "application/json")

    def log_message(self, *args) -> None:
        pass


def serve() -> None:
    print(f"http://localhost:{PORT}" + (f" (re-label, saves to {labels_path()})" if REDO else ""), flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


def status() -> None:
    items, props, done, checked = load_items(), proposals(), saved(), audits()
    sample = train_sample(items)
    for fold in ("dev", "train", "test"):
        ids = [r["id"] for run in audit_runs(fold) for r in run]
        a = [i for i in ids if i in checked]
        if a:
            moved = sum((checked[i]["intent"], checked[i]["product"]) != (props[i]["intent"], props[i]["product"]) for i in a)
            line = f"audit {fold}: {len(a)}/{len(ids)} audited, Claude changed {PROPOSER[fold]} on {moved}"
            seen = [i for i in a if i in done]
            if seen:
                same = sum((done[i]["intent"], done[i]["product"]) == (checked[i]["intent"], checked[i]["product"]) for i in seen)
                line += f"; owner kept Claude's label on {same}/{len(seen)}"
            print(line)
    reviewed = [i for i in sample if i in done and i in props]
    if reviewed:
        for field in ("intent", "product"):
            kept = sum(done[i][field] == props[i][field] for i in reviewed)
            lo, hi = wilson(len(reviewed) - kept, len(reviewed))
            print(f"train sample: Haiku's {field} changed on {len(reviewed) - kept}/{len(reviewed)} of {len(sample)} "
                  f"(95% interval {lo:.1%}-{hi:.1%})")
    for fold in ("train", "dev", "test"):
        part = [r for r in items if r["split"] == fold]
        if not part:
            continue
        rev = [done[r["id"]] for r in part if r["id"] in done]
        line = f"{fold:5} {len(part):5} comments, {sum(r['id'] in props for r in part):5} proposed, {len(rev):5} saved"
        agreed = [r for r in part if r["id"] in done and r["id"] in props]
        if agreed:
            same = sum(done[r["id"]]["intent"] == props[r["id"]]["intent"] for r in agreed)
            prod = sum(done[r["id"]]["product"] == props[r["id"]]["product"] for r in agreed)
            line += f"; owner kept the intent of {same}/{len(agreed)}, the product of {prod}/{len(agreed)}"
        print(line)
        counts = {i: sum(r["intent"] == i for r in rev) for i in INTENTS}
        if rev:
            print("      " + ", ".join(f"{k} {v}" for k, v in counts.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--relabel", action="store_true", help="work on the 10%% re-label of test, in relabel/")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--extra", nargs="*", default=[], help="split=count from outside the labeled windows")
    for name in ("brief", "check", "audit-brief", "audit-check"):
        p = sub.add_parser(name)
        p.add_argument("fold", choices=("train", "dev", "test"))
        p.add_argument("n", type=int)
    sub.add_parser("serve")
    sub.add_parser("status")
    args = ap.parse_args()
    global REDO
    REDO = args.relabel
    if REDO and args.cmd == "sample":
        raise SystemExit("sample rebuilds items.jsonl; run it without --relabel")
    if args.cmd == "sample":
        sample({k: int(v) for k, v in (e.split("=") for e in args.extra)})
    elif args.cmd == "brief":
        brief(args.fold, args.n)
    elif args.cmd == "check":
        raise SystemExit(0 if check(args.fold, args.n) else 1)
    elif args.cmd == "audit-brief":
        audit_brief(args.fold, args.n)
    elif args.cmd == "audit-check":
        raise SystemExit(0 if check(args.fold, args.n, audit=True) else 1)
    elif args.cmd == "serve":
        serve()
    else:
        status()


if __name__ == "__main__":
    main()
