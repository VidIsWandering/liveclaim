import numpy as np

from liveclaim.collector.postprocess import VadSettings, split_long_segments


def test_long_segments_are_cut_at_the_quietest_point():
    energy = np.ones(3000)  # 60 s of 20 ms frames
    energy[450] = 0.0  # a pause at 9.0 s
    energy[1200] = 0.0  # a pause at 24.0 s
    out = split_long_segments([(0, 40_000)], energy, VadSettings())
    assert out[0] == (0, 9_000)
    assert out[1] == (9_000, 24_000)
    assert all(end - start <= 15_000 for start, end in out)
    assert out[-1][1] == 40_000


def test_short_segments_untouched_and_no_tiny_tail():
    energy = np.ones(3000)
    assert split_long_segments([(1_000, 5_000)], energy, VadSettings()) == [(1_000, 5_000)]
    out = split_long_segments([(0, 16_000)], energy, VadSettings())
    assert all(end - start >= 1_000 for start, end in out) and out[-1][1] == 16_000
