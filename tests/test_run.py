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
