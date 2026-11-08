import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from layer_c import collapse, evenly, key, pinned_at, seconds


def test_evenly_keeps_everything_when_there_are_few():
    assert evenly([1, 2, 3], 5) == [1, 2, 3]


def test_evenly_spreads_over_the_whole_list():
    picked = evenly(list(range(100)), 4)
    assert picked == [12, 37, 62, 87]


def test_pinned_at_finds_the_card_on_screen():
    cat = {"products": [{"code": "P01", "pinned": [[0, 1000]]}, {"code": "P02", "pinned": [[1000, 5000]]}]}
    assert pinned_at(cat, 999) == "P01" and pinned_at(cat, 1000) == "P02" and pinned_at(cat, 5000) is None


def test_seconds_reads_minutes_and_seconds():
    assert seconds("10:00") == 600 and seconds("03:36") == 216


def test_key_ignores_case_spaces_and_the_ways_of_typing_zero_dong():
    assert key("0 đ") == key("Od") == key("0₫") == key("0d") == "0đ"
    assert key("TÔI YÊU CARYOPHY!") == key("tôi yêu caryophy") and key("❤️") == "❤️"


def test_collapse_folds_repeats_within_two_minutes_of_the_kept_one():
    cs = [{"id": "a", "t_ms": 0, "text": "0đ"}, {"id": "b", "t_ms": 1000, "text": "Ask"},
          {"id": "c", "t_ms": 60_000, "text": "0 d"}, {"id": "d", "t_ms": 119_999, "text": "0đ"},
          {"id": "e", "t_ms": 120_000, "text": "0đ"}]
    kept = collapse(cs)
    assert [(c["id"], c["copies"]) for c in kept] == [("a", ["c", "d"]), ("b", []), ("e", [])]
    assert "copies" not in cs[0]
