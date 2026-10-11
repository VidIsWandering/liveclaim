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


def test_short_segments_merge_across_short_pauses_and_tiny_leftovers_drop():
    from liveclaim.collector.postprocess import merge_short_segments

    segs = [(0, 4_000), (4_300, 4_700), (4_900, 9_000), (12_000, 12_300), (20_000, 26_000), (26_200, 26_600)]
    out = merge_short_segments(segs, VadSettings())
    # 0.4 s blip after a 0.3 s pause joins the first segment; normal-length neighbours stay apart
    assert out[:2] == [(0, 4_700), (4_900, 9_000)]
    # isolated 0.3 s blip (3 s away from neighbours) is dropped
    assert (12_000, 12_300) not in out
    # trailing 0.4 s blip after a 0.2 s pause is merged
    assert out[-1] == (20_000, 26_600)


def test_merge_respects_the_15_second_cap():
    from liveclaim.collector.postprocess import merge_short_segments

    out = merge_short_segments([(0, 14_800), (14_900, 15_400)], VadSettings())
    assert out == [(0, 14_800), (14_900, 15_400)] or out == [(0, 14_800)]
    assert all(b - a <= 15_000 for a, b in out)


def test_session_lock_is_exclusive(tmp_path):
    import pytest

    from liveclaim.collector.postprocess import SessionBusy, is_locked, session_lock

    assert not is_locked(tmp_path)
    with session_lock(tmp_path):
        assert is_locked(tmp_path)
        with pytest.raises(SessionBusy), session_lock(tmp_path):
            pass
    assert not is_locked(tmp_path)
