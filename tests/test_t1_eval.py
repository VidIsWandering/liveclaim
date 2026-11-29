import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from t1_eval import chars, distance, found, rates, ref_tokens, score_one, spoken, words


def test_reference_drops_tags_and_keeps_only_confirmed_names():
    tokens, names = ref_tokens("mua <e>Kiehl's</e> và <e>sờ qua lình?</e> nha [?] <e>[?]</e> [chồng tiếng]")
    assert tokens == ["mua", "kiehl", "s", "và", "sờ", "qua", "lình", "nha", None, None]
    assert names == [["kiehl", "s"]]


def test_wildcard_absorbs_any_run_at_no_cost():
    assert distance(["a", None, "d"], ["a", "b", "c", "d"]) == 0
    assert distance(["a", None, "d"], ["a", "d"]) == 0
    assert distance([None], []) == 0
    assert distance(["a", None], ["x", "y"]) == 1
    assert distance(["a", "b"], ["a", "c", "b"]) == 1
    assert distance(["x", "y", "z"], []) == 3


def test_chars_keep_the_wildcard_as_one_item():
    assert chars(["ab", None, "c"]) == ["a", "b", None, "c"]


def test_name_found_across_spaces_but_on_word_boundaries():
    assert found(["la", "roche", "posay"], ["mua", "laroche", "posay", "đi"])
    assert found(["b3"], ["serum", "b3"])
    assert not found(["b3"], ["serumb3"])
    assert not found(["retinol"], ["rì", "te", "non"])


def test_score_counts_words_chars_and_names():
    row = score_one("thoa <e>retinol</e> trước [?]", "THOA RETINOL TRƯỚC NHA EM")
    assert row == (0, 3, 0, len("thoaretinoltrước"), 1, 1)
    wer, _cer, recall = rates([row, score_one("hai từ", "hai")])
    assert wer == 1 / 5 and recall == 1.0
    assert rates([score_one("không tên", "không tên")])[2] is None


def test_numbers_are_compared_as_spoken():
    assert [spoken(n) for n in (0, 5, 10, 15, 21, 24, 40, 199)] == [
        "không", "năm", "mười", "mười lăm", "hai mươi mốt", "hai mươi bốn", "bốn mươi", "một chín chín"]
    assert words("Vita-10 và B3") == ["vita", "mười", "và", "b", "ba"]
    assert found(words("Vita 10"), words("THOI VITA MƯỜI XONG"))
