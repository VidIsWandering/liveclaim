from liveclaim.collector.comments import CommentFilter


def chat(msg_id, created):
    return {"common": {"msgId": msg_id, "createTime": str(created)}, "content": "x"}


def test_a_repeated_message_and_a_backlog_comment_are_skipped():
    f = CommentFilter(started_ms=1_000_000)
    assert f.skip(chat("a", 1_000_500)) is None
    assert f.skip(chat("b", 2_000_000)) is None
    assert f.skip(chat("a", 1_000_500)) == "repeat"  # sent again on reconnecting
    assert f.skip(chat("c", 1_000_000 - 39 * 60_000)) == "before"  # backlog sent on connecting
    assert f.skip(chat("c", 1_000_000 - 39 * 60_000)) == "repeat"


def test_small_clock_skew_and_missing_fields_keep_the_comment():
    f = CommentFilter(started_ms=1_000_000)
    assert f.skip(chat("a", 1_000_000 - 2_000)) is None
    assert f.skip({"content": "no common"}) is None
    assert f.skip({"common": {"msgId": "z", "createTime": None}}) is None
