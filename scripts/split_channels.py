"""Fix the channel-level train/dev/test split of ViLiveClaim (docs/02-du-lieu.md §6).

    uv run python scripts/split_channels.py [--archive /mnt/d/liveclaim/sessions] [--out dataset/split.json]

Only channels with at least one usable session (liveclaim.dataset.sessions) enter the dataset. A
channel is eligible for dev or test when it has at least 2 usable sessions, people speak at least
half of the time on average, and its product-card screening is known and at least 70% in domain.
Per group, the eligible channels are shuffled with a fixed seed: the first 2 go to test, the next 2
to dev; every other channel is train. Agreed with the user on 19/10/2026. The output holds channel
codes, session ids and aggregate numbers only, so it is committed.
"""

import argparse
import json
import random
from collections import defaultdict
from datetime import date
from pathlib import Path

from liveclaim.collector.audit import audit_session
from liveclaim.dataset.sessions import load_sessions, off_domain_channels, usable

SEED = 363
GROUPS = ("official", "koc", "seller")
PER_SPLIT = {"test": 2, "dev": 2}
MIN_SESSIONS, MIN_SPEECH, MIN_DOMAIN = 2, 50, 0.7


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", type=Path, default=Path("/mnt/d/liveclaim/sessions"))
    ap.add_argument("--out", type=Path, default=Path("dataset/split.json"))
    args = ap.parse_args()

    sessions = load_sessions(args.archive)
    off = off_domain_channels(sessions)
    by_channel = defaultdict(list)
    for s in usable(sessions):
        by_channel[s.code].append(s)
    channels = []
    for code, ss in sorted(by_channel.items()):
        speech = [audit_session(s.path)[0].get("speech%") or 0 for s in ss]
        known = [s.share for s in ss if s.share is not None]
        c = {"code": code, "group": ss[0].group, "sessions": sorted(s.id for s in ss),
             "days": len({s.id.split("_")[1][:8] for s in ss}), "hours": round(sum(s.minutes for s in ss) / 60, 1),
             "speech_pct": round(sum(speech) / len(speech)), "domain_share": round(sum(known) / len(known), 2) if known else None,
             "screened_out": code in off}
        c["eligible"] = (len(ss) >= MIN_SESSIONS and c["speech_pct"] >= MIN_SPEECH and not c["screened_out"]
                         and c["domain_share"] is not None and c["domain_share"] >= MIN_DOMAIN)
        channels.append(c)

    rng = random.Random(SEED)
    for g in GROUPS:
        pool = sorted(c["code"] for c in channels if c["group"] == g and c["eligible"])
        rng.shuffle(pool)
        picks = {"test": pool[:PER_SPLIT["test"]], "dev": pool[PER_SPLIT["test"]:PER_SPLIT["test"] + PER_SPLIT["dev"]]}
        for c in channels:
            if c["group"] == g:
                c["split"] = next((name for name, codes in picks.items() if c["code"] in codes), "train")

    out = {"version": 1, "date": date.today().isoformat(), "seed": SEED,
           "criteria": {"usable_session": "liveclaim.dataset.sessions.usable", "eligible_dev_test":
                        f">= {MIN_SESSIONS} usable sessions, mean speech >= {MIN_SPEECH}%, known in-domain share >= {MIN_DOMAIN}, not screened out",
                        "per_group": PER_SPLIT},
           "channels": channels}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for split in ("test", "dev", "train"):
        part = [c for c in channels if c["split"] == split]
        print(f"{split:<5} {len(part):2d} channels, {sum(len(c['sessions']) for c in part):3d} sessions, "
              f"{sum(c['hours'] for c in part):5.1f} h: " + " ".join(f"{c['code']}({c['group'][0]})" for c in part))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
