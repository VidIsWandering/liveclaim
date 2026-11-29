from liveclaim.dataset.catalog import (
    nearest_keyframe,
    pinned_intervals,
    same_product,
    size_variants,
)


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


def test_size_variants_group_names_that_differ_only_in_size():
    products = [("P01", "Cerave Hydrating Cleanser 473ML, dạng gel"), ("P02", "Kem dưỡng 50ml"),
                ("P03", "Cerave Hydrating Cleanser 236ML dạng gel"), ("P04", "?"), ("P05", "?"),
                ("P06", "Serum 10ml/30ml"), ("P07", "Serum 30ml"), ("P08", "Combo 2 Kem dưỡng 50ml"), ("P09", "Toner")]
    v = size_variants(products)
    assert same_product("P01", "P03", v) and same_product("P06", "P07", v)
    assert not same_product("P04", "P05", v)  # unnamed entries stand alone
    assert not same_product("P02", "P08", v)  # a combo is not a size
    assert same_product("NONE", "NONE", v) and not same_product("P09", "NONE", v)
