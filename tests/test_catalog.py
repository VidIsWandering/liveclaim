from liveclaim.dataset.catalog import nearest_keyframe, pinned_intervals


def test_pinned_intervals_merge_repins_and_close_at_end():
    changes = [(1000, "a"), (5000, "a"), (9000, None), (12000, "b"), (15000, "a")]
    assert pinned_intervals(changes, end_ms=20000) == {"a": [[1000, 9000], [15000, 20000]], "b": [[12000, 15000]]}


def test_pinned_intervals_unsorted_and_empty():
    assert pinned_intervals([], end_ms=1000) == {}
    assert pinned_intervals([(500, None), (100, "x")], end_ms=1000) == {"x": [[100, 500]]}


def test_nearest_keyframe():
    frames = [{"file": "k1.jpg", "session_ms": 0}, {"file": "k2.jpg", "session_ms": 5000},
              {"file": "k3.jpg", "session_ms": 10000}]
    assert nearest_keyframe(frames, 6000) == "k2.jpg"
    assert nearest_keyframe(frames, 8000) == "k3.jpg"
    assert nearest_keyframe(frames, 99999) == "k3.jpg"
    assert nearest_keyframe([], 10) is None
