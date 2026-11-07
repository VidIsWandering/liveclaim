import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("confluent_kafka")

from liveclaim.legal import load_chunks
from liveclaim.services.assessor import CACHE_SCORE, Assessor, chunk_view, reusable
from liveclaim.t4 import PREFIX_IDS, Precedent

CHUNKS = {c.id: c for c in load_chunks()}
ALERT = {"alert_id": "a", "session_id": "s", "texts": ["trị mụn"], "rules": ["R01"], "aspect": "CONG_DUNG", "risk": "VI_PHAM",
         "product": "P01", "emitted_ms": 1}


class FakeEmbed:
    def query(self, text):
        return np.zeros(3)

    def passage(self, text):
        return np.ones(3)


class FakeStore:
    def __init__(self, near):
        self.near = near
        self.written = []

    def search(self, vector, k):
        return self.near

    def upsert(self, rows):
        self.written += [p for _, p in rows]


def good_llm(system, user):
    return {"risk": "VI_PHAM", "articles": [PREFIX_IDS[0]], "reason": "Nói như thuốc."}


def broken_llm(system, user):
    raise ValueError("bad json")


def make(near, llm=good_llm):
    store = FakeStore(near)
    return Assessor(FakeEmbed(), store, llm, CHUNKS), store


def test_a_close_precedent_skips_the_llm():
    near = [Precedent("trị mụn luôn", "VI_PHAM", ("R01",), CACHE_SCORE + 0.01)]
    assessor, _ = make(near, broken_llm)
    out = assessor.assess(ALERT)
    assert out["source"] == "precedent" and out["risk"] == "VI_PHAM"
    assert "nd-342-2025-ndcp:D4:K2" in [a["id"] for a in out["articles"]]


def test_a_moderator_precedent_comes_before_a_nearer_one():
    near = [Precedent("a", "VI_PHAM", (), 0.97), Precedent("b", "KHONG_RUI_RO", (), 0.93, "moderator")]
    assert reusable(near).text == "b"


def test_far_precedents_go_to_the_llm_and_the_answer_is_kept():
    near = [Precedent("khác", "CAN_CAN_CU", ("R12",), 0.85)]
    assessor, store = make(near)
    out = assessor.assess(ALERT)
    assert out["source"] == "llm" and out["articles"][0]["id"] == PREFIX_IDS[0]
    assert store.written[0]["source"] == "llm" and store.written[0]["text"] == "trị mụn"


def test_a_failed_llm_falls_back_to_the_vote_and_writes_no_precedent():
    near = [Precedent("x", "CAN_CAN_CU", ("R12",), 0.8), Precedent("y", "CAN_CAN_CU", ("R12",), 0.8)]
    assessor, store = make(near, broken_llm)
    out = assessor.assess(ALERT)
    assert out["source"] == "vote" and out["risk"] == "CAN_CAN_CU" and store.written == []


def test_no_precedents_and_no_llm_still_gives_an_assessment():
    assessor, _ = make([], broken_llm)
    assert assessor.assess(ALERT)["risk"] == "VI_PHAM"


def test_citations_are_verbatim_and_carry_the_status():
    view = chunk_view(["tt-06-2011-byt:PL03:4"], CHUNKS)
    assert view[0]["text"] == CHUNKS["tt-06-2011-byt:PL03:4"].text and view[0]["status"] == "check"


def test_a_review_writes_moderator_precedents():
    assessor, store = make([])
    assessor.review({"texts": ["a", "b"], "risk": "KHONG_RUI_RO", "rules": [], "aspect": "GIA"})
    assert [p["source"] for p in store.written] == ["moderator", "moderator"]
