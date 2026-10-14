import asyncio
import logging
import time

from liveclaim.collector.recorder import VideoPart, watch_progress


class FakeProc:
    def __init__(self, lines: list[str]):
        self.lines = lines
        self.terminated = 0

    @property
    def stdout(self):
        async def lines():
            for line in self.lines:
                yield line.encode() + b"\n"
        return lines()

    def terminate(self):
        self.terminated += 1


def watch(lines: list[str], started_s_ago: float) -> tuple[FakeProc, VideoPart]:
    part = VideoPart(file="video_00.flv", started_ms=int((time.time() - started_s_ago) * 1000))
    proc = FakeProc(lines)
    asyncio.run(watch_progress(proc, part, logging.getLogger("test"), limit_s=20))
    return proc, part


def test_part_behind_the_wall_clock_is_ended_once():
    proc, part = watch(["out_time_us=N/A", "out_time_us=50000000", "progress=continue", "out_time_us=51000000"], 100)
    assert proc.terminated == 1 and 49 < part.lag_resync_s < 52


def test_part_in_step_with_the_wall_clock_is_left_alone():
    proc, part = watch(["out_time_us=95000000", "out_time_ms=95000000", "progress=continue"], 100)
    assert proc.terminated == 0 and part.lag_resync_s is None
