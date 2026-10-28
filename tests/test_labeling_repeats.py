import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from labeling_review import unlabeled_repeats


def span(u, text, nth=1):
    return {"u": u, "text": text, "nth": nth, "aspect": "GIA", "risk": "KHONG_RUI_RO", "rules": [], "product": "P01"}


def window(*texts):
    return {"utterances": [{"text": t} for t in texts]}


def test_a_labeled_pitch_line_repeated_elsewhere_is_reported():
    w = window("hôm nay đang sale nha", "mấy chị ơi đang sale giá rất hời", "chào cả nhà")
    lab = {"spans": [span(0, "đang sale")], "skips": {"1": "KEU_GOI", "2": "KEU_GOI"}}
    assert [(u, s["text"]) for u, s in unlabeled_repeats(w, lab)] == [(1, "đang sale")]


def test_covered_out_of_domain_and_partial_words_are_not_reported():
    w = window("đang sale nha", "đang sale và đang sale", "dầu gội đang sale", "đang salem")
    lab = {"spans": [span(0, "đang sale"), span(1, "đang sale"), span(1, "đang sale", nth=2)],
           "skips": {"2": "NGOAI_PHAM_VI", "3": "KHONG_RO"}}
    assert unlabeled_repeats(w, lab) == []


def test_a_second_occurrence_in_the_same_utterance_is_reported_once():
    w = window("đang sale nha", "đang sale rồi đang sale")
    lab = {"spans": [span(0, "đang sale"), span(1, "đang sale")], "skips": {}}
    assert [u for u, _ in unlabeled_repeats(w, lab)] == [1]


def test_overlapping_with_an_existing_span_counts_as_seen():
    # the proposer chose a different extent around the same words: not a missed repeat
    w = window("giá rất hời luôn", "giá rất hời luôn mấy chị")
    lab = {"spans": [span(0, "giá rất hời luôn"), span(1, "rất hời luôn mấy chị")], "skips": {}}
    assert unlabeled_repeats(w, lab) == []
