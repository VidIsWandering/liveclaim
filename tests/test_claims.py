import json

from liveclaim.dataset.claims import load_eval, skip_map, val_channels, window_examples
from liveclaim.text import normalize, word_span, words_of


def test_asr_styles_reduce_to_the_same_words():
    assert words_of("Dưỡng trắng, sáng da nè.") == words_of("DƯỠNG TRẮNG SÁNG DA NÈ")


def test_decomposed_input_is_composed():
    assert words_of("Dạ") == ["dạ"]


def test_character_range_maps_to_word_range():
    _, owner = normalize("ôi, trắng da nha")
    assert word_span(owner, 5, 13) == (1, 3)
    assert word_span(owner, 3, 4) is None


def test_skip_ranges_expand():
    assert skip_map({"1-2": "KEU_GOI", "4": "MO_TA"}) == {1: "KEU_GOI", 2: "KEU_GOI", 4: "MO_TA"}


def window(*texts):
    return {"session_id": "CH01_x", "group": "koc",
            "utterances": [{"utterance_id": f"u{i}", "text": t} for i, t in enumerate(texts)]}


def test_examples_keep_context_and_word_spans():
    labels = {"spans": [{"u": 2, "text": "trắng da", "aspect": "CONG_DUNG", "risk": "CAN_CAN_CU"}],
              "skips": {"1": "AO_GIAC"}}
    examples, stats = window_examples(window("chào cả nhà", "nhạc nhạc", "dùng trắng da nha."), labels)
    assert [e["id"] for e in examples] == ["u0", "u2"]
    assert examples[1]["spans"] == [[1, 3, "CONG_DUNG", "CAN_CAN_CU"]]
    assert examples[1]["context"] == [["chào", "cả", "nhà"], ["nhạc", "nhạc"]]
    assert stats["dropped_utterances"] == 1


def test_nth_picks_a_later_occurrence():
    labels = {"spans": [{"u": 0, "text": "giá tốt", "nth": 2, "aspect": "GIA", "risk": "KHONG_RUI_RO"}]}
    examples, _ = window_examples(window("giá tốt nha giá tốt"), labels)
    assert examples[0]["spans"] == [[3, 5, "GIA", "KHONG_RUI_RO"]]


def test_validation_channels_come_from_train_only():
    channels = [{"code": f"C{i}", "split": "train" if i < 9 else "test",
                 "group": ("official", "koc", "seller")[i % 3]} for i in range(12)]
    picked = val_channels({"channels": channels}, {c["code"] for c in channels})
    assert len(picked) == 7 and not picked & {"C9", "C10", "C11"}


def _batch(root, name, reviewed):
    batch = root / "main" / name
    batch.mkdir(parents=True)
    (batch / "windows.json").write_text(json.dumps([{"window": 1, "window_id": f"{name}_w1"}]))
    (batch / "audited_labels.json").write_text(json.dumps({"windows": {"1": {"spans": [], "skips": {}}}}))
    if reviewed:
        (batch / "review_user.txt").write_text("ok")


def test_test_set_takes_only_reviewed_batches(tmp_path):
    _batch(tmp_path, "t01", reviewed=True)
    _batch(tmp_path, "t02", reviewed=False)
    (tmp_path / "main" / "test").mkdir()  # the hand-labeling folder is not a batch
    pairs, unreviewed = load_eval("test", tmp_path)
    assert [w["window_id"] for w, _ in pairs] == ["t01_w1"]
    assert unreviewed == ["t02"]


def test_dev_set_keeps_unreviewed_batches_as_provisional(tmp_path):
    _batch(tmp_path, "d01", reviewed=True)
    _batch(tmp_path, "d02", reviewed=False)
    pairs, unreviewed = load_eval("dev", tmp_path)
    assert len(pairs) == 2 and unreviewed == ["d02"]
