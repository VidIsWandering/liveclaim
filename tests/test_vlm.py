import json

import requests

from liveclaim.services.vlm import MAX_AGE_S, NONE, handle, parse_answer, request_body

REQUEST = {"session_id": "s", "utterance_id": "u", "t_ms": 5000, "end_ms": 5000, "speech": ["a", "b"],
           "tracker": "P01", "confidence": 0.3, "emitted_ms": 1, "asked_ms": 1_000_000}


class FakeReader:
    def __init__(self, catalog=(("P01", "kem"), ("P02", "serum")), frame=b"jpg"):
        self.catalog_rows, self.image = list(catalog), frame

    def catalog(self, session_id):
        return self.catalog_rows

    def frame(self, session_id, t_ms):
        return self.image


def test_the_answer_is_limited_to_the_catalog_and_none():
    body = request_body(b"jpg", ["x"], [("P01", "kem")])
    enum = body["response_format"]["json_schema"]["schema"]["properties"]["product"]["enum"]
    assert enum == ["P01", NONE] and body["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg")


def test_an_unknown_code_reads_as_none():
    assert parse_answer(json.dumps({"product": "P09"}), ["P01"]) == NONE
    assert parse_answer(json.dumps({"product": "P01"}), ["P01"]) == "P01"


def test_an_old_request_is_dropped_without_a_call():
    def ask(body):
        raise AssertionError("no call for a stale request")
    out = handle(REQUEST, FakeReader(), ask, now_ms=REQUEST["asked_ms"] + int(MAX_AGE_S * 1000) + 1)
    assert out["status"] == "stale" and out["product"] is None and out["kind"] == "vision"


def test_a_fresh_request_is_answered():
    out = handle(REQUEST, FakeReader(), lambda body: json.dumps({"product": "P02"}), now_ms=REQUEST["asked_ms"])
    assert out["status"] == "answered" and out["product"] == "P02" and out["utterance_id"] == "u"


def test_no_frame_or_no_catalog_means_no_call():
    assert handle(REQUEST, FakeReader(frame=None), None, now_ms=REQUEST["asked_ms"])["status"] == "no_input"
    assert handle(REQUEST, FakeReader(catalog=()), None, now_ms=REQUEST["asked_ms"])["status"] == "no_input"


def test_a_failed_call_is_an_error_answer_not_a_crash():
    def ask(body):
        raise requests.ConnectionError("down")
    out = handle(REQUEST, FakeReader(), ask, now_ms=REQUEST["asked_ms"])
    assert out["status"] == "error" and out["product"] is None
