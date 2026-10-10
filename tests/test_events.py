import json

from TikTokLive.proto import User, WebcastChatMessage

from liveclaim.collector.anonymize import Anonymizer
from liveclaim.collector.events import decode_message

ANON = Anonymizer("test-salt")


def test_chat_message_is_decoded_and_anonymized():
    msg = WebcastChatMessage(content="kem này có trị mụn không shop", user=User(id=123, nickname="Hoa"))
    rec = decode_message("WebcastChatMessage", bytes(msg), ANON)
    assert rec["method"] == "WebcastChatMessage"
    assert rec["size"] == len(bytes(msg))
    assert rec["data"]["content"] == "kem này có trị mụn không shop"
    assert rec["data"]["user"] == {"anon_id": ANON.hash_id("123")}
    assert "Hoa" not in json.dumps(rec, ensure_ascii=False)


def test_unknown_method_keeps_no_payload():
    rec = decode_message("SomeFutureMessage", b"\x08\x01", ANON)
    assert rec["data"] is None
    assert rec["error"] == "unknown_method"
    assert rec["size"] == 2
