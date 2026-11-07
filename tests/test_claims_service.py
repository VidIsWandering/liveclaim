import pytest

pytest.importorskip("onnxruntime")

from fastapi.testclient import TestClient

from liveclaim.services.claims import create_app
from liveclaim.t2 import Claim


class FakeModel:
    def __init__(self):
        self.calls = []

    def extract(self, items):
        self.calls.append(items)
        return [[Claim(0, 1, items[0][0], "GIA", "KHONG_RUI_RO", 0.9)]]


def test_each_text_is_extracted_alone():
    model = FakeModel()
    with TestClient(create_app(model)) as client:
        res = client.post("/extract", json={"items": [{"text": "a"}, {"text": "b", "context": ["c"]}]})
        assert [row[0]["text"] for row in res.json()["items"]] == ["a", "b"]
        assert model.calls == [[("a", [])], [("b", ["c"])]]
        assert "t2_utterances_total 2" in client.get("/metrics").text
