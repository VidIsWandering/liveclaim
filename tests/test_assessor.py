import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("confluent_kafka")

from liveclaim.legal import load_chunks
from liveclaim.services.assessor import (
    CACHE_SCORE,
    DRAFT_MAX_AGE_MS,
    Assessor,
    chunk_view,
    reusable,
)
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
    assert assessor.draft(out) is None


def test_a_moderator_precedent_comes_before_a_nearer_one():
    near = [Precedent("a", "VI_PHAM", (), 0.97), Precedent("b", "KHONG_RUI_RO", (), 0.93, "moderator")]
    assert reusable(near).text == "b"


def test_the_legal_basis_goes_out_before_the_llm_is_asked():
    calls = []
    near = [Precedent("khác", "CAN_CAN_CU", ("R12",), 0.85), Precedent("nữa", "CAN_CAN_CU", ("R12",), 0.84)]
    assessor, _ = make(near, lambda system, user: calls.append(user) or "x")
    out = assessor.assess(ALERT)
    assert calls == [] and out["source"] == "pending" and out["drafted_ms"] is None
    # T2 says VI_PHAM alone: the alert stands, but a violation needs the precedents' vote
    assert out["risk"] == "CAN_CAN_CU" and out["t2_risk"] == "VI_PHAM" and out["agree"] is False
    assert [a["id"] for a in out["articles"]] == ["nd-342-2025-ndcp:D4:K2"]


def test_the_llm_only_explains_and_writes_no_precedent():
    near = [Precedent("khác", "VI_PHAM", ("R01",), 0.85, why="Nói như thuốc."), Precedent("nữa", "CAN_CAN_CU", ("R12",), 0.84)]
    seen = []
    assessor, store = make(near, lambda system, user: seen.append(user) or good_llm(system, user))
    first = assessor.assess(ALERT)
    out = assessor.draft(first, now_ms=first["assessed_ms"] + 1000)
    assert out["source"] == "llm" and out["reason"].startswith("Lời nói") and store.written == []
    assert out["drafted_ms"] and out["assessed_ms"] == first["assessed_ms"] and out["articles"] == first["articles"]
    assert '"khác": Nói như thuốc.' in seen[0] and "trị mụn" in seen[0]


def test_the_vote_can_raise_the_level():
    near = [Precedent(str(i), "VI_PHAM", ("R01",), 0.85) for i in range(4)]
    assessor, _ = make(near)
    out = assessor.assess({**ALERT, "risk": "CAN_CAN_CU"})
    assert out["risk"] == "VI_PHAM" and out["t2_risk"] == "CAN_CAN_CU" and out["vote_risk"] == "VI_PHAM"


def test_a_failed_llm_leaves_level_and_citations_intact():
    near = [Precedent("x", "VI_PHAM", ("R01",), 0.8), Precedent("y", "VI_PHAM", ("R01",), 0.8)]
    assessor, _ = make(near, broken_llm)
    first = assessor.assess(ALERT)
    out = assessor.draft(first, now_ms=first["assessed_ms"])
    assert out["source"] == "template" and out["risk"] == "VI_PHAM" and out["articles"] and out["agree"] is True
    assert '"x"' in out["reason"] and out["drafted_ms"]


def test_a_stale_draft_keeps_the_template_without_asking():
    assessor, _ = make([Precedent("x", "VI_PHAM", ("R01",), 0.8)], broken_llm)
    first = assessor.assess(ALERT)
    out = assessor.draft(first, now_ms=first["assessed_ms"] + DRAFT_MAX_AGE_MS + 1)
    assert out["source"] == "template" and out["reason"] == first["reason"]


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


def test_on_demand_the_assessment_waits_for_a_request():
    calls = []
    near = [Precedent("x", "VI_PHAM", ("R01",), 0.8, why="Nói như thuốc.")]
    assessor = Assessor(FakeEmbed(), FakeStore(near), lambda system, user: calls.append(user) or "Lời nói gán công dụng trị mụn.", CHUNKS,
                        on_demand=True)
    first = assessor.assess(ALERT)
    assessor.remember(first)
    assert first["source"] == "on_request" and calls == []
    late = first["assessed_ms"] + DRAFT_MAX_AGE_MS + 5000  # opened long after the alert: counts from the request
    out = assessor.on_request({"alert_id": "a", "requested_ms": late - 1000}, now_ms=late)
    assert out["source"] == "llm" and out["reason"] == "Lời nói gán công dụng trị mụn." and out["requested_ms"] == late - 1000
    assert len(calls) == 1


def test_after_a_restart_the_request_carries_the_alert():
    assessor = Assessor(FakeEmbed(), FakeStore([Precedent("x", "VI_PHAM", ("R01",), 0.8)]), good_llm, CHUNKS,
                        on_demand=True)
    assert assessor.on_request({"alert_id": "a", "requested_ms": 1}) is None
    out = assessor.on_request({"alert_id": "a", "requested_ms": 10**13, "alert": ALERT}, now_ms=10**13)
    assert out["source"] == "llm" and out["alert_id"] == "a"


def test_a_worded_precedent_needs_no_request():
    assessor = Assessor(FakeEmbed(), FakeStore([Precedent("trị mụn", "VI_PHAM", ("R01",), CACHE_SCORE + 0.01)]),
                        broken_llm, CHUNKS, on_demand=True)
    first = assessor.assess(ALERT)
    assessor.remember(first)
    assert first["source"] == "precedent" and assessor.on_request({"alert_id": "a", "requested_ms": 1}) is None


def test_a_draft_that_only_repeats_the_claim_keeps_the_template():
    near = [Precedent("x", "VI_PHAM", ("R01",), 0.8)]
    assessor, _ = make(near, lambda system, user: "trị mụn")
    first = assessor.assess(ALERT)
    out = assessor.draft(first, now_ms=first["assessed_ms"])
    assert out["source"] == "template" and out["reason"] == first["reason"]
