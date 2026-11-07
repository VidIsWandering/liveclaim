import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

from liveclaim.t2 import decode_tags, merge_spans


def test_decode_joins_a_span_and_splits_on_a_new_aspect():
    tags = ["O", "B-GIA", "I-GIA", "B-GIA", "I-KHUYEN_MAI", "O", "I-GIA"]
    assert decode_tags(tags) == [(1, 3, "GIA"), (3, 4, "GIA"), (4, 5, "KHUYEN_MAI"), (6, 7, "GIA")]


def test_decode_closes_a_span_at_the_end():
    assert decode_tags(["B-GIA", "I-GIA"]) == [(0, 2, "GIA")]


def test_io_tags_decode_as_runs():
    assert decode_tags(["I-GIA", "I-GIA", "O", "I-GIA"]) == [(0, 2, "GIA"), (3, 4, "GIA")]


def test_merge_joins_near_fragments_of_one_aspect_and_drops_leftovers():
    spans = [(5, 6, "A"), (8, 14, "A"), (15, 17, "A"), (30, 31, "A"), (16, 18, "B")]
    assert merge_spans(spans, 4, 2) == [(5, 17, "A"), (16, 18, "B")]
