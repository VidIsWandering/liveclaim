import gzip
import json

from liveclaim.replay.timeline import ROOM_EVERY_MS, build_timeline

STARTED = 1_700_000_000_000


def make_session(tmp_path):
    d = tmp_path / "CH99_20261012T000000Z"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({
        "session_id": d.name, "channel_code": "CH99", "group": "seller", "started_ms": STARTED,
        "duration_s": 120.0, "room": {"title": "test"}}), encoding="utf-8")
    utts = [{"part": 0, "start_ms": 1000, "end_ms": 4000, "session_ms": 1000, "duration_ms": 3000, "utterance_id": "u0"},
            {"part": 0, "start_ms": 60000, "end_ms": 70000, "session_ms": 60000, "duration_ms": 10000, "utterance_id": "u1"}]
    (d / "utterances.jsonl").write_text("".join(json.dumps(u) + "\n" for u in utts), encoding="utf-8")
    (d / "keyframes.jsonl").write_text(json.dumps({"file": "keyframes/00_00001.jpg", "session_ms": 5}) + "\n", encoding="utf-8")
    events = [
        {"recv_ms": STARTED + 2000, "method": "WebcastChatMessage", "data": {"user": {"anon_id": "a1"}, "content": "còn hàng không"}},
        {"recv_ms": STARTED + 3000, "method": "WebcastRoomUserSeqMessage", "data": {"total": "12", "totalUser": "100"}},
        {"recv_ms": STARTED + 3500, "method": "WebcastRoomUserSeqMessage", "data": {"total": "13", "totalUser": "101"}},
        {"recv_ms": STARTED + 9000, "method": "WebcastOecLiveShoppingMessage", "data": {"actionType": 1, "popProduct": {"productId": "p1"}}},
        {"recv_ms": STARTED + 50000, "method": "WebcastOecLiveShoppingMessage", "data": {"actionType": 2}},
        {"recv_ms": STARTED + 51000, "method": "WebcastChatMessage", "data": None},
    ]
    with gzip.open(d / "events.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)
    return d


def test_timeline_order_topics_and_payloads(tmp_path):
    msgs = build_timeline(make_session(tmp_path))
    assert [m.t_ms for m in msgs] == sorted(m.t_ms for m in msgs)
    assert msgs[0].payload["type"] == "start" and msgs[-1].payload["type"] == "end" and msgs[-1].t_ms == 120_000
    topics = [m.topic for m in msgs]
    assert topics.count("lc.utterance") == 2 and topics.count("lc.comment") == 1
    assert topics.count("lc.room") == 1  # the second viewer count came within ROOM_EVERY_MS
    assert ROOM_EVERY_MS > 500
    u0 = next(m for m in msgs if m.topic == "lc.utterance")
    assert u0.t_ms == 4000 and u0.payload["audio_path"].endswith("/CH99_20261012T000000Z/audio/u0.flac")
    shopping = [m.payload for m in msgs if m.topic == "lc.shopping"]
    assert [(s["kind"], s["product_id"]) for s in shopping] == [("pop", "p1"), ("unpop", None)]
    assert all(m.key == "CH99_20261012T000000Z" and m.payload["v"] == 1 for m in msgs)


def test_timeline_window(tmp_path):
    msgs = build_timeline(make_session(tmp_path), start_ms=30_000, end_ms=80_000)
    inner = [m for m in msgs if m.topic != "lc.session"]
    assert all(30_000 <= m.t_ms <= 80_000 for m in inner)
    assert [m.payload["utterance_id"] for m in inner if m.topic == "lc.utterance"] == ["u1"]
    assert msgs[0].t_ms == 30_000 and msgs[-1].t_ms == 80_000
