"""Choose the 10-minute labeling windows of the main round (docs/02-du-lieu.md §5.1, guideline v2 §5).

    uv run python scripts/select_windows.py [--split dataset/split.json] [--out dataset/windows.json]

Test and dev: 2 windows per channel from 2 different sessions, one inside the first half hour of
its session and one inside the second, at random positions. Train: 1 window per channel; half of
the train channels (drawn with the seed) get a random window, the other half the usable window
richest in rule hits (an utterance with a VI_PHAM hit counts three times), so that the model sees
more risky claims; test and dev stay random so that their numbers are not tilted towards the rule
engine. The pilot window of CH23 (labeled and reviewed, guideline v2) stays as that channel's train
window. The pilot windows of CH11 (stock clearance, guideline v2 Q10) and CH40 (a test channel
since 19/10, labeled by Claude) are not used, and no window is drawn from their pilot sessions.

A window is usable when people speak at least half of it, it holds at least 50 utterances, at most
10% of them are PhoWhisper loops or empty, it lies inside one video part, and the product cards
pinned during it are at least half in domain (checked when at least 2 minutes of card time are
known). An unusable draw is drawn again, up to 50 times per slot. The output holds session ids,
offsets and counts only, so it is committed.
"""

import argparse
import json
import random
from datetime import date
from pathlib import Path

from liveclaim.rules.engine import match

ARCHIVE = Path("/mnt/d/liveclaim/sessions")
TRANSCRIPTS = Path("data/transcripts/phowhisper")
CATALOGS = Path("data/derived/catalog")
SEED = 363
WINDOW_MS = 10 * 60 * 1000
HALF_MS = 30 * 60 * 1000
MAX_LOOP_RATIO = 2.4  # PhoWhisper repetition loops (scripts/asr_wer.py, scripts/rule_probe.py)
MIN_SPEECH, MIN_UTTS, MAX_LOOPS, MIN_DOMAIN, MIN_KNOWN_CARD_MS = 0.5, 50, 0.1, 0.5, 2 * 60 * 1000
DRAWS = 50
IN_DOMAIN = {"skincare", "bodycare"}
PILOT_KEPT = {"CH23_20261011T055512Z"}  # its window start comes from the pilot file
PILOT_SESSIONS = {"CH23_20261011T055512Z", "CH11_20261011T055503Z", "CH40_20261011T125002Z"}


class Session:
    def __init__(self, sid: str):
        self.id = sid
        d = ARCHIVE / sid
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        self.duration_ms = int(m["duration_s"] * 1000)
        self.parts = [(i, p["started_ms"] - m["started_ms"], int(p["duration_s"] * 1000)) for i, p in enumerate(m["video_parts"])]
        text = {}
        for line in (TRANSCRIPTS / f"{sid}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            text[r["utterance_id"]] = (r.get("text") or "", r.get("compression_ratio", 0))
        self.utts = []
        for line in (d / "utterances.jsonl").open(encoding="utf-8"):
            u = json.loads(line)
            t, ratio = text.get(u["utterance_id"], ("", 0))
            loop = ratio > MAX_LOOP_RATIO or not t.strip()
            hits = [] if loop else match(t)
            u.update(loop=loop, hit=bool(hits), vi_pham=any(h.level == "VI_PHAM" for h in hits))
            self.utts.append(u)
        cat = CATALOGS / f"{sid}.json"
        self.cards = []  # (start, end, in_domain or None) in session ms
        if cat.exists():
            for p in json.loads(cat.read_text(encoding="utf-8"))["products"]:
                known = p.get("domain_class") not in (None, "unknown")
                for a, b in p.get("pinned") or []:
                    self.cards.append((a, b, (p["domain_class"] in IN_DOMAIN) if known else None))

    def part_at(self, start: int):
        for i, offset, dur in self.parts:
            if offset <= start and start + WINDOW_MS <= offset + dur:
                return i, start - offset
        return None

    def window(self, start: int) -> dict | None:
        """Stats of the window starting at session ms `start`, or None when it is not usable."""
        located = self.part_at(start)
        if located is None:
            return None
        part, part_start = located
        utts = [u for u in self.utts if u["part"] == part and u["start_ms"] >= part_start and u["end_ms"] <= part_start + WINDOW_MS]
        if len(utts) < MIN_UTTS:
            return None
        speech = sum(u["duration_ms"] for u in utts) / WINDOW_MS
        loops = sum(u["loop"] for u in utts) / len(utts)
        known_ms = in_ms = 0
        for a, b, ok in self.cards:
            overlap = max(0, min(b, start + WINDOW_MS) - max(a, start))
            if overlap and ok is not None:
                known_ms += overlap
                in_ms += overlap if ok else 0
        domain = in_ms / known_ms if known_ms >= MIN_KNOWN_CARD_MS else None
        if speech < MIN_SPEECH or loops > MAX_LOOPS or (domain is not None and domain < MIN_DOMAIN):
            return None
        return {"session_id": self.id, "part": part, "part_start_ms": part_start, "session_start_ms": start,
                "utterances": len(utts), "speech_share": round(speech, 2), "loop_share": round(loops, 3),
                "card_domain_share": None if domain is None else round(domain, 2),
                "rule_hits": sum(u["hit"] for u in utts), "vi_pham_hits": sum(u["vi_pham"] for u in utts)}


def random_window(s: Session, lo: int, hi: int, rng: random.Random) -> dict | None:
    latest = min(hi, s.duration_ms) - WINDOW_MS
    if latest < lo:
        return None
    for _ in range(DRAWS):
        w = s.window(rng.randrange(lo, latest + 1, 1000))
        if w:
            return w
    return None


def richest_window(sessions: list[Session], rng: random.Random) -> dict | None:
    best, best_score = [], -1
    for s in sessions:
        for start in range(0, s.duration_ms - WINDOW_MS + 1, 60_000):
            w = s.window(start)
            if not w:
                continue
            score = 3 * w["vi_pham_hits"] + w["rule_hits"]
            if score > best_score:
                best, best_score = [w], score
            elif score == best_score:
                best.append(w)
    return rng.choice(best) if best else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", type=Path, default=Path("dataset/split.json"))
    ap.add_argument("--pilot", type=Path, default=Path("data/labeling/pilot/windows.json"))
    ap.add_argument("--out", type=Path, default=Path("dataset/windows.json"))
    args = ap.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    pilot_start = {w["session_id"]: w["window_start_ms"] for w in json.loads(args.pilot.read_text(encoding="utf-8"))}
    rng = random.Random(SEED)
    chosen, missing = [], []

    def add(c: dict, w: dict | None, method: str) -> None:
        if w is None:
            missing.append(f"{c['code']} ({method})")
            return
        w = {"window_id": f"{w['session_id']}_t{w['session_start_ms'] // 1000:04d}", "split": c["split"],
             "channel": c["code"], "group": c["group"], "method": method, **w}
        chosen.append(w)

    channels = sorted(split["channels"], key=lambda c: (("test", "dev", "train").index(c["split"]), c["code"]))
    for c in [c for c in channels if c["split"] in ("test", "dev")]:
        sessions = [Session(sid) for sid in c["sessions"] if sid not in PILOT_SESSIONS]
        rng.shuffle(sessions)
        picked, used = [], set()
        halves = [((0, HALF_MS), "random first half"), ((HALF_MS, 2 * HALF_MS), "random second half")]
        for (lo, hi), method in halves:  # each half from a different session
            for s in sessions:
                if s.id not in used and (w := random_window(s, lo, hi, rng)):
                    picked.append((w, method))
                    used.add(s.id)
                    break
        for s in sessions:  # a half no session could fill: any position in another session
            if len(picked) < 2 and s.id not in used and (w := random_window(s, 0, s.duration_ms, rng)):
                picked.append((w, "random, any half"))
                used.add(s.id)
        for w, method in picked:
            add(c, w, method)
        if len(picked) < 2:
            missing.append(f"{c['code']} ({2 - len(picked)} of 2 windows)")

    train = [c for c in channels if c["split"] == "train"]
    kept = [c for c in train if any(sid in PILOT_KEPT for sid in c["sessions"])]
    rest = [c for c in train if c not in kept]
    order = [c["code"] for c in rest]
    rng.shuffle(order)
    rich = set(order[: (len(train) // 2)])  # with the pilot window counted as random: half rich, half random
    for c in kept:
        sid = next(sid for sid in c["sessions"] if sid in PILOT_KEPT)
        w = Session(sid).window(pilot_start[sid])
        w = w or {"session_id": sid, "session_start_ms": pilot_start[sid], "part": 0, "part_start_ms": pilot_start[sid]}
        add(c, w, "pilot (random)")
    for c in rest:
        sessions = [Session(sid) for sid in c["sessions"] if sid not in PILOT_SESSIONS]
        if c["code"] in rich:
            add(c, richest_window(sessions, rng), "rule-rich")
        else:
            rng.shuffle(sessions)
            add(c, next((w for s in sessions if (w := random_window(s, 0, s.duration_ms, rng))), None), "random")

    out = {"version": 1, "date": date.today().isoformat(), "seed": SEED, "window_ms": WINDOW_MS,
           "usable_window": {"min_speech_share": MIN_SPEECH, "min_utterances": MIN_UTTS, "max_loop_share": MAX_LOOPS,
                             "min_card_domain_share": MIN_DOMAIN, "card_time_checked_from_ms": MIN_KNOWN_CARD_MS},
           "windows": chosen, "not_found": missing}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for part in ("test", "dev", "train"):
        ws = [w for w in chosen if w["split"] == part]
        print(f"{part:<5} {len(ws):2d} windows, {sum(w.get('utterances', 0) for w in ws):5d} utterances, "
              f"{sum(w.get('rule_hits', 0) for w in ws):4d} with a rule hit, {sum(w.get('vi_pham_hits', 0) for w in ws):3d} VI_PHAM")
    if missing:
        print("not found:", ", ".join(missing))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
