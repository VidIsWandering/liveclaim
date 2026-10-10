import json

from liveclaim.collector.tiktok import parse_room_status

STREAM_DATA = json.dumps(
    {
        "data": {
            "hd": {
                "main": {
                    "flv": "https://pull/hd.flv",
                    "hls": "https://pull/hd.m3u8",
                    "sdk_params": json.dumps({"resolution": "720x1280", "v_rtbitrate": 1798000, "VCodec": "h264"}),
                }
            },
            "ao": {"main": {"flv": "https://pull/ao.flv", "sdk_params": "{}"}},
        }
    }
)


def payload(status: int, with_stream: bool = True) -> dict:
    room = {"status": status, "title": "SALE 10.10", "startTime": 1791589906, "liveRoomStats": {"userCount": 17}}
    if with_stream:
        room["streamData"] = {"pull_data": {"stream_data": STREAM_DATA}}
    return {
        "data": {
            "user": {"id": "1", "uniqueId": "shop", "nickname": "Shop", "roomId": "99", "verified": True},
            "stats": {"followerCount": 1000},
            "liveRoom": room,
        }
    }


def test_live_room_with_streams():
    s = parse_room_status("shop", payload(2))
    assert s.exists and s.live
    assert (s.room_id, s.title, s.viewers, s.followers) == ("99", "SALE 10.10", 17, 1000)
    hd = s.best_variant(("hd",))
    assert (hd.quality, hd.resolution, hd.bitrate_bps, hd.vcodec) == ("hd", "720x1280", 1798000, "h264")
    assert s.best_variant(("sd", "ld")).quality in {"hd", "ao"}  # falls back to what exists


def test_offline_room_has_no_variants():
    s = parse_room_status("shop", payload(4))
    assert s.exists and not s.live and s.variants == []


def test_restricted_live_room_has_no_streams():
    s = parse_room_status("shop", payload(2, with_stream=False))
    assert s.live and s.variants == [] and s.best_variant() is None


def test_record_drops_signed_urls_by_default():
    rec = parse_room_status("shop", payload(2)).to_record()
    assert all("flv_url" not in v for v in rec["variants"])
