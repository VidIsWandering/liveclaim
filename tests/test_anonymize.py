import json

import pytest

from liveclaim.collector.anonymize import Anonymizer


@pytest.fixture
def anon() -> Anonymizer:
    return Anonymizer("test-salt")


def test_user_objects_collapse_to_stable_hash(anon):
    event = {
        "content": "còn deal srm ko ạ",
        "user": {"id": "1000000000000000001", "nickname": "Lan", "displayId": "lan.123", "avatarThumb": {"urlList": ["x"]}},
    }
    out = anon.scrub(event)
    assert out["content"] == event["content"]
    assert set(out["user"]) == {"anon_id"}
    assert out["user"]["anon_id"] == anon.hash_id("1000000000000000001")
    assert "Lan" not in json.dumps(out) and "lan.123" not in json.dumps(out)


def test_nested_users_in_lists_are_scrubbed(anon):
    event = {"ranksList": [{"user": {"idStr": "1", "nickname": "A"}, "rank": 1}]}
    out = anon.scrub(event)
    assert out["ranksList"][0] == {"user": {"anon_id": anon.hash_id("1")}, "rank": 1}


def test_commentator_id_score_is_dropped(anon):
    scores = [{"version": "commentator_id", "score": "1000000000000000001"}, {"version": "default", "score": "5"}]
    out = anon.scrub({"commentQualityScores": scores})["commentQualityScores"]
    assert out[0]["score"] is None
    assert anon.scrub({"commentQualityScores": out})["commentQualityScores"] == out  # idempotent
    assert out[1] == {"version": "default", "score": "5"}


def test_hash_depends_on_salt():
    assert Anonymizer("a").hash_id("42") != Anonymizer("b").hash_id("42")


def test_empty_salt_rejected():
    with pytest.raises(ValueError):
        Anonymizer("")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("chốt đơn sdt 0912345678 nha", "chốt đơn sdt <PHONE> nha"),
        ("0912 345 678 lấy 2 hộp", "<PHONE> lấy 2 hộp"),
        ("+84 912.345.678", "<PHONE>"),
        ("giá 1.500.000 còn 199k", "giá 1.500.000 còn 199k"),
        ("mua 2 tặng 1, voucher 6-12%", "mua 2 tặng 1, voucher 6-12%"),
    ],
)
def test_phone_numbers_masked_in_comment_text(anon, text, expected):
    assert anon.scrub({"content": text}) == {"content": expected}


def test_bare_person_ids_and_id_only_people_are_hashed(anon):
    event = {
        "targetUserId": "6711674634767025154",
        "violationUserId": 6711674634767025154,
        "operator": {"id": "6963523989022131201"},
        "fanTicketRoomNotice": {"userFanTicket": [{"userId": "6847415751834797057", "fanTicket": "12"}]},
        "common": {"roomId": "7694977280405211922", "msgId": "7695015628219878151"},
    }
    out = anon.scrub(event)
    assert out["targetUserId"] == anon.hash_id("6711674634767025154") == out["violationUserId"]
    assert out["operator"] == {"anon_id": anon.hash_id("6963523989022131201")}
    assert out["fanTicketRoomNotice"]["userFanTicket"][0] == {"userId": anon.hash_id("6847415751834797057"),
                                                              "fanTicket": "12"}
    assert out["common"] == event["common"]  # room and message ids are not people


def test_scrub_is_idempotent(anon):
    once = anon.scrub({"user": {"id": "1", "nickname": "A"}, "targetUserId": "6711674634767025154"})
    assert anon.scrub(once) == once
