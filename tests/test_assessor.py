import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("confluent_kafka")

from liveclaim.legal import load_chunks
from liveclaim.services.assessor import CACHE_SCORE, Assessor, chunk_view, reusable
from liveclaim.t4 import Precedent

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
    return "Lời nói có dấu hiệu nói như thuốc."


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


def test_the_llm_only_explains_and_writes_no_precedent():
    near = [Precedent("khác", "CAN_CAN_CU", ("R12",), 0.85), Precedent("nữa", "CAN_CAN_CU", ("R12",), 0.84)]
    assessor, store = make(near)
    out = assessor.assess(ALERT)
    assert out["source"] == "llm" and out["reason"].startswith("Lời nói") and store.written == []
    assert out["risk"] == "VI_PHAM" and out["agree"] is False
    assert [a["id"] for a in out["articles"]] == ["nd-342-2025-ndcp:D4:K2"]


def test_the_vote_can_raise_the_level():
    near = [Precedent(str(i), "VI_PHAM", ("R01",), 0.85) for i in range(4)]
    assessor, _ = make(near)
    out = assessor.assess({**ALERT, "risk": "CAN_CAN_CU"})
    assert out["risk"] == "VI_PHAM" and out["t2_risk"] == "CAN_CAN_CU" and out["vote_risk"] == "VI_PHAM"


def test_a_failed_llm_leaves_level_and_citations_intact():
    near = [Precedent("x", "VI_PHAM", ("R01",), 0.8), Precedent("y", "VI_PHAM", ("R01",), 0.8)]
    assessor, _ = make(near, broken_llm)
    out = assessor.assess(ALERT)
    assert out["source"] == "template" and out["risk"] == "VI_PHAM" and out["articles"] and out["agree"] is True
    assert '"x"' in out["reason"]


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
