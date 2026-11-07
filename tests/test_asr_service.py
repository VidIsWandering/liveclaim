import io
import json

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from liveclaim.services.asr import Item, Transcriber, create_app, webhdfs_url
from liveclaim.services.hotwords import catalog_hotwords


class FakeStream:
    def __init__(self, hotwords):
        self.hotwords = hotwords
        self.samples = 0
        self.result = None

    def accept_waveform(self, rate, audio):
        self.samples = len(audio)


class FakeRecognizer:
    def create_stream(self, hotwords=""):
        return FakeStream(hotwords)

    def decode_streams(self, streams):
        for s in streams:
            s.result = type("R", (), {"text": f"{s.samples}|{s.hotwords}"})


def flac(seconds=0.5, rate=16000):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(seconds * rate), dtype="float32"), rate, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def reader(files, calls=None):
    def read(path):
        if calls is not None:
            calls.append(path)
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]
    return read


CATALOG = "hdfs://namenode:8020/liveclaim/raw/s1/catalog.json"


def item(uid, path, session="s1"):
    return Item(utterance_id=uid, session_id=session, audio_path=path)


def test_hotwords_keep_latin_brand_words():
    catalog = {"products": [{"name": "Kem dưỡng Caryophy (Skin Repair) 50ml"}, {"name": None}]}
    assert catalog_hotwords(catalog) == ["CARYOPHY", "REPAIR", "SKIN"]


def test_webhdfs_url_keeps_the_path():
    assert webhdfs_url("hdfs://namenode:8020/a/b.flac", "http://nn:9870") == \
        "http://nn:9870/webhdfs/v1/a/b.flac?op=OPEN&user.name=root"


def test_batch_uses_session_hotwords_and_reads_the_catalog_once():
    calls = []
    files = {"a": flac(), "b": flac(1.0), CATALOG: json.dumps({"products": [{"name": "Caryophy"}]}).encode()}
    t = Transcriber(FakeRecognizer(), reader(files, calls))
    out = t.transcribe([item("u1", "a"), item("u2", "b")])
    assert out[0] == {"utterance_id": "u1", "audio_s": 0.5, "text": "8000|CARYOPHY"}
    assert out[1]["text"] == "16000|CARYOPHY"
    assert calls.count(CATALOG) == 1


def test_hotwords_are_refreshed_after_the_ttl():
    now = [0.0]
    calls = []
    t = Transcriber(FakeRecognizer(), reader({"a": flac(), CATALOG: b'{"products": []}'}, calls), lambda: now[0])
    t.transcribe([item("u1", "a")])
    now[0] = 301.0
    t.transcribe([item("u2", "a")])
    assert calls.count(CATALOG) == 2


def test_missing_clip_fails_only_that_item():
    t = Transcriber(FakeRecognizer(), reader({"a": flac()}))
    out = t.transcribe([item("u1", "gone"), item("u2", "a")])
    assert "error" in out[0] and "text" not in out[0]
    assert out[1]["text"].startswith("8000|")
    assert t.counters["errors"] == 1


def test_wrong_sample_rate_is_an_item_error():
    t = Transcriber(FakeRecognizer(), reader({"a": flac(rate=8000)}))
    assert "sample rate" in t.transcribe([item("u1", "a")])[0]["error"]


def test_http_endpoints():
    t = Transcriber(FakeRecognizer(), reader({"a": flac()}))
    with TestClient(create_app(t)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        res = client.post("/transcribe", json={"items": [item("u1", "a").model_dump()]})
        assert res.json()["items"][0]["text"].startswith("8000|")
        assert "asr_utterances_total 1" in client.get("/metrics").text
