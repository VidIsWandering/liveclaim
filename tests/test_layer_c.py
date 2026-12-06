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


def test_runs_keep_the_comments_of_written_briefs(tmp_path, monkeypatch):
    import json

    import layer_c

    items = [{"id": f"S{s}:{i}", "split": "train", "session_id": f"S{s}", "t_ms": i} for s in (1, 2, 3) for i in range(3)]
    (tmp_path / "items.jsonl").write_text("\n".join(json.dumps(r) for r in items) + "\n", encoding="utf-8")
    (tmp_path / "train_01.txt").write_text("## Phiên S2\n[S2:0] 00:00 | ghim -\n[S2:2] 00:00 | ghim -\n",
                                           encoding="utf-8")
    monkeypatch.setattr(layer_c, "WORK", tmp_path)
    monkeypatch.setattr(layer_c, "ITEMS", tmp_path / "items.jsonl")
    monkeypatch.setattr(layer_c, "BRIEF_SIZE", 4)
    got = [[r["id"] for r in run] for run in layer_c.runs("train")]
    assert got[0] == ["S2:0", "S2:2"]
    assert got[1:] == [["S1:0", "S1:1", "S1:2", "S2:1"], ["S3:0", "S3:1", "S3:2"]]


def test_audit_runs_take_all_of_test_without_splitting_a_session(tmp_path, monkeypatch):
    import json

    import layer_c

    items = ([{"id": f"S{s}:{i}", "split": "test", "session_id": f"S{s}", "t_ms": i} for s in (1, 2, 3) for i in range(3)]
             + [{"id": "D1:0", "split": "dev", "session_id": "D1", "t_ms": 0}])
    (tmp_path / "items.jsonl").write_text("\n".join(json.dumps(r) for r in items) + "\n", encoding="utf-8")
    monkeypatch.setattr(layer_c, "WORK", tmp_path)
    monkeypatch.setattr(layer_c, "ITEMS", tmp_path / "items.jsonl")
    monkeypatch.setattr(layer_c, "AUDIT_SIZE", 5)
    got = [[r["id"] for r in run] for run in layer_c.audit_runs("test")]
    assert sorted(i for run in got for i in run) == sorted(r["id"] for r in items if r["split"] == "test")
    assert all(len({i.split(":")[0] for i in run}) == len(run) // 3 for run in got)


def test_train_audit_scope_is_the_sample_and_the_unsure_rest(monkeypatch):
    import layer_c

    items = [{"id": f"S:{i}", "split": "train"} for i in range(10)] + [{"id": "D:0", "split": "dev"}]
    monkeypatch.setattr(layer_c, "train_sample", lambda items: {"S:0", "S:1"})
    props = {"S:0": {}, "S:1": {"unsure": True}, "S:2": {"unsure": True}, "S:3": {}, "D:0": {"unsure": True}}
    assert layer_c.train_audit_scope(items, props) == {"S:0", "S:1", "S:2"}


def test_mask_mentions_hides_usernames_and_display_names():
    import layer_c

    assert layer_c.mask_mentions("@Lê Bích Ngọc alo bạn ơi") == "@user alo bạn ơi"
    assert layer_c.mask_mentions("@thaihuan99 sáng : srm") == "@user sáng : srm"
    assert layer_c.mask_mentions("@srm, da dầu...") == "@user, da dầu..."
    assert layer_c.mask_mentions("mã 6 xuống nữa k shop ơi @") == "mã 6 xuống nữa k shop ơi @"
    assert layer_c.mask_mentions("Bielenda với 377 nào trắng hơn ạ @@") == "Bielenda với 377 nào trắng hơn ạ @@"
    assert layer_c.mask_mentions("@Cưng ơii.") == "@user ơii."
