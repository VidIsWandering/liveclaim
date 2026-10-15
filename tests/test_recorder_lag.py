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


def test_bounded_does_not_wait_for_a_slow_unwind():
    from liveclaim.collector.recorder import bounded

    async def stubborn():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            await asyncio.sleep(1)  # a slow close handshake while being cancelled
            raise

    async def quick():
        return 1

    async def main():
        t = time.monotonic()
        finished = await bounded(stubborn(), 0.2)
        took = time.monotonic() - t
        return finished, took, await bounded(quick(), 1)

    finished, took, quick_finished = asyncio.run(main())
    assert not finished and took < 0.5 and quick_finished


def test_wait_wall_returns_on_completion_or_at_the_wall_deadline():
    from liveclaim.collector.recorder import wait_wall

    async def main():
        t = time.monotonic()
        await wait_wall([asyncio.ensure_future(asyncio.sleep(5))], time.time() + 0.3)
        at_deadline = time.monotonic() - t
        t = time.monotonic()
        await wait_wall([asyncio.ensure_future(asyncio.sleep(0.1))], time.time() + 5)
        return at_deadline, time.monotonic() - t

    at_deadline, on_completion = asyncio.run(main())
    assert 0.25 < at_deadline < 1 and on_completion < 0.5
