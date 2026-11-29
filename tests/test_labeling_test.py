import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import labeling_test as tl
import merge_proposals


def test_draft_segments_follow_the_latest_pin_and_fill_gaps_with_none():
    pins = [["00:10", "03:00", "P01"], ["02:00", "05:00", "P02"], ["07:00", "10:00", "P01"]]
    assert [s[:3] for s in tl.draft_segments(pins)] == [
        ["00:00", "02:00", "P01"],  # the 10 s before the first pin fold into it
        ["02:00", "05:00", "P02"],
        ["05:00", "07:00", "NONE"],
        ["07:00", "10:00", "P01"],
    ]


def test_draft_segments_fold_short_runs_and_cover_the_window():
    pins = [["00:00", "04:00", "P01"], ["04:00", "04:20", "P03"], ["04:20", "10:00", "P01"]]
    assert [s[:3] for s in tl.draft_segments(pins)] == [["00:00", "10:00", "P01"]]
    assert [s[:3] for s in tl.draft_segments([])] == [["00:00", "10:00", "NONE"]]


def test_byte_range():
    assert tl.byte_range(None, 100) is None
    assert tl.byte_range("bytes=0-", 100) == (0, 99)
    assert tl.byte_range("bytes=10-19", 100) == (10, 19)
    assert tl.byte_range("bytes=90-200", 100) == (90, 99)
    assert tl.byte_range("bytes=-10", 100) == (90, 99)
    assert tl.byte_range("bytes=50-10", 100) is None
    assert tl.byte_range("items=0-1", 100) is None


SPAN = {"text": "kiềm dầu", "aspect": "CONG_DUNG", "risk": "CAN_CAN_CU", "rules": ["R12"], "product": "P01",
        "flags": [], "why": "", "refs": []}


def test_saved_state_keeps_the_last_line_of_each_utterance():
    lines = [{"u": 0, "skip": "KEU_GOI"}, {"u": 0, "spans": [SPAN]}, {"u": 1, "skip": "MO_TA"}, {"u": 1, "spans": []},
             {"segments": [["00:00", "10:00", "NONE", ""]]}, {"segments": [["00:00", "10:00", "P01", ""]]},
             {"catalog": {"code": "X01", "domain": "skincare", "name": "a", "why": "b"}},
             {"catalog": {"code": "X02", "domain": "skincare", "name": "c", "why": "d"}},
             {"catalog": {"code": "X01", "deleted": True}}]
    state = tl.saved_state(lines)
    assert state["decisions"] == {"0": {"spans": [SPAN]}}
    assert state["segments"] == [["00:00", "10:00", "P01", ""]]
    assert [c["code"] for c in state["catalog"]] == ["X02"]


@pytest.fixture
def batch(tmp_path, monkeypatch):
    pilot = tmp_path / "pilot.json"
    pilot.write_text(json.dumps({"skip_codes": {"KEU_GOI": ["chào", "HD2.1"], "MO_TA": ["mô tả", "HD2.3"]}}), encoding="utf-8")
    monkeypatch.setattr(merge_proposals, "PILOT", pilot)
    d = tmp_path / "test"
    d.mkdir()
    windows = [{"window": 1, "window_id": "CH01_x_t0001", "session_id": "CH01_x", "group": "koc", "title": "t",
                "catalog_text": "P01 [skincare] Kem A", "pins": [],
                "utterances": [{"time": "00:01", "text": "em này kiềm dầu tốt", "start": 1.0, "end": 3.0},
                               {"time": "00:04", "text": "chào cả nhà", "start": 4.0, "end": 5.0}]}]
    (d / "windows.json").write_text(json.dumps(windows, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(tl, "BATCH", d)
    return d


def write_lines(d: Path, lines: list[dict]) -> None:
    (d / "hand_w1.jsonl").write_text("".join(json.dumps({"window": 1, **x, "saved_at": 1}, ensure_ascii=False) + "\n"
                                             for x in lines), encoding="utf-8")


def test_export_refuses_until_every_utterance_is_decided(batch):
    write_lines(batch, [{"u": 0, "spans": [SPAN]}])
    with pytest.raises(SystemExit):
        tl.export()
    assert not (batch / "audited_labels.json").exists()


def test_export_refuses_while_unsure_is_set(batch):
    write_lines(batch, [{"u": 0, "spans": [SPAN | {"flags": ["UNSURE"]}]}, {"u": 1, "skip": "KEU_GOI"},
                        {"segments": [["00:00", "10:00", "P01", ""]]}])
    with pytest.raises(SystemExit):
        tl.export()


def test_export_writes_labels_in_the_reviewed_batch_format(batch):
    write_lines(batch, [{"u": 0, "skip": "MO_TA"}, {"u": 0, "spans": [SPAN | {"product": "X01"}]}, {"u": 1, "skip": "KEU_GOI"},
                        {"catalog": {"code": "X01", "domain": "skincare", "name": "kem B", "why": "câu 0"}},
                        {"segments": [["00:00", "10:00", "P01", ""]]}])
    tl.export()
    labels = json.loads((batch / "audited_labels.json").read_text(encoding="utf-8"))
    w = labels["windows"]["1"]
    assert w["spans"] == [{"u": 0, **SPAN, "product": "X01"}]
    assert w["skips"] == {"1": "KEU_GOI"}
    assert w["catalog_add"][0]["code"] == "X01" and w["catalog_add"][0]["by"] == "owner"
    assert labels["annotator"].startswith("Owner, hand-labeled")
    assert (batch / "review_user.txt").exists()
