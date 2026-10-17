from datetime import datetime

from liveclaim.collector.run import next_clock_time


def test_next_clock_time_rolls_over_midnight():
    evening = datetime(2026, 10, 10, 21, 30)
    assert next_clock_time("23:00", evening) == datetime(2026, 10, 10, 23, 0)
    assert next_clock_time("01:00", evening) == datetime(2026, 10, 11, 1, 0)
    assert next_clock_time("21:30", evening) == datetime(2026, 10, 11, 21, 30)


def test_active_codes_sees_unfinished_fresh_sessions(tmp_path):
    import json
    import os
    import time

    from liveclaim.collector.run import active_codes

    live = tmp_path / "CH05_20261011T050000Z"
    live.mkdir()
    (live / "events.jsonl").write_text("{}\n")
    done = tmp_path / "CH06_20261011T040000Z"
    done.mkdir()
    (done / "manifest.json").write_text(json.dumps({}))
    stale = tmp_path / "CH07_20261010T040000Z"
    stale.mkdir()
    (stale / "events.jsonl").write_text("{}\n")
    old = time.time() - 3600
    os.utime(stale / "events.jsonl", (old, old))
    assert active_codes(tmp_path) == {"CH05"}


def test_same_day_repeats_only_for_under_recorded_groups_after_a_gap():
    from collections import Counter

    from liveclaim.collector.run import Limits, repeat_allowed

    limits = Limits(max_parallel=4)
    recorded = Counter({"official": 900, "koc": 180, "seller": 120})  # minutes; average 400
    now = 10 * 3600 * 1000
    four_h_ago, one_h_ago = now - 4 * 3600 * 1000, now - 3600 * 1000
    assert repeat_allowed("seller", 1, 1, four_h_ago, recorded, limits, now)
    assert not repeat_allowed("official", 1, 1, four_h_ago, recorded, limits, now)  # over-recorded group
    assert not repeat_allowed("seller", 1, 1, one_h_ago, recorded, limits, now)  # too soon
    assert not repeat_allowed("seller", 0, 0, None, recorded, limits, now)  # not a repeat: first pass
    assert not repeat_allowed("seller", 2, 2, four_h_ago, recorded, limits, now)  # daily max reached
    assert not repeat_allowed("seller", 1, 5, four_h_ago, recorded, limits, now)  # channel total reached


def test_groups_above_average_share_a_slot_cap():
    from collections import Counter

    from liveclaim.collector.run import Limits, ahead_capped

    limits = Limits(max_parallel=4, ahead_slots=2)
    recorded = Counter({"official": 1370, "koc": 680, "seller": 445})  # minutes; average 832
    assert not ahead_capped("official", ["official", "koc"], recorded, limits)
    assert ahead_capped("official", ["official", "official"], recorded, limits)
    assert not ahead_capped("koc", ["official", "official", "seller"], recorded, limits)  # under-recorded group
    assert not ahead_capped("official", ["official", None], recorded, limits)  # session of a channel not listed
    near_even = Counter({"official": 650, "koc": 600, "seller": 580})  # average 610
    assert not ahead_capped("official", ["official"] * 3, near_even, limits)  # within 10% of average: no cap


def test_official_channels_stop_at_three_sessions():
    from collections import Counter

    from liveclaim.collector.run import Limits, repeat_allowed

    limits = Limits()
    assert limits.total_cap("official") == 3 and limits.total_cap("koc") == 5 and limits.total_cap("seller") == 5
    assert Limits(group_totals=()).total_cap("official") == 5
    recorded = Counter({"official": 900, "koc": 180, "seller": 120})
    now, gap = 10 * 3600 * 1000, 4 * 3600 * 1000
    assert repeat_allowed("seller", 1, 4, now - gap, recorded, limits, now)  # 4 < 5
    assert not repeat_allowed("seller", 1, 5, now - gap, recorded, limits, now)


def test_recent_viewers_keeps_fresh_live_observations(tmp_path):
    import json
    from datetime import UTC, datetime, timedelta

    from liveclaim.collector.run import recent_viewers

    now = datetime.now(UTC)
    rows = [
        {"observed_at": (now - timedelta(hours=2)).isoformat(), "username": "old", "live": True, "viewers": 900},
        {"observed_at": (now - timedelta(minutes=5)).isoformat(), "username": "busy", "live": True, "viewers": 260},
        {"observed_at": (now - timedelta(minutes=5)).isoformat(), "username": "quiet", "live": True, "viewers": None},
        {"observed_at": (now - timedelta(minutes=5)).isoformat(), "username": "off", "live": False, "viewers": 50},
    ]
    obs = tmp_path / "observations.jsonl"
    obs.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert recent_viewers(obs) == {"busy": 260, "quiet": 0, "off": 0}
    assert recent_viewers(tmp_path / "missing.jsonl") == {}
