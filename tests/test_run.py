from datetime import datetime

from liveclaim.collector.run import next_clock_time


def test_next_clock_time_rolls_over_midnight():
    evening = datetime(2026, 10, 10, 21, 30)
    assert next_clock_time("23:00", evening) == datetime(2026, 10, 10, 23, 0)
    assert next_clock_time("01:00", evening) == datetime(2026, 10, 11, 1, 0)
    assert next_clock_time("21:30", evening) == datetime(2026, 10, 11, 21, 30)
