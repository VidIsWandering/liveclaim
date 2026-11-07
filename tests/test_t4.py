import json

import pytest

from liveclaim.legal import load_chunks
from liveclaim.t4 import (
    PREFIX_IDS,
    Precedent,
    articles_of,
    parse_reply,
    request_body,
    schema,
    system_prompt,
    user_prompt,
    vote,
)


def test_every_prefix_article_is_in_the_corpus_verbatim():
    chunks = {c.id: c for c in load_chunks()}
    assert all(i in chunks for i in PREFIX_IDS)
    text = system_prompt(chunks)
    assert chunks["nd-342-2025-ndcp:D4:K2"].text in text


def test_the_schema_limits_citations_to_the_prefix():
    assert schema()["properties"]["articles"]["items"]["enum"] == PREFIX_IDS


def test_prompt_lists_precedents_and_the_claim():
    text = user_prompt("trị mụn", "CONG_DUNG", "P01", [Precedent("hết mụn luôn", "VI_PHAM", ("R01",))])
    assert '"hết mụn luôn" → VI_PHAM (R01)' in text and '"trị mụn"' in text and "P01" in text


def test_prompt_without_precedents_or_product():
    text = user_prompt("x", "GIA", None, [])
    assert "(không có)" in text and "chưa rõ" in text


def test_reply_is_filtered_to_known_articles():
    reply = {"risk": "VI_PHAM", "articles": [PREFIX_IDS[0], "bịa:D99"], "reason": "r"}
    assert parse_reply(json.dumps(reply))["articles"] == [PREFIX_IDS[0]]


def test_bad_risk_is_an_error():
    with pytest.raises(ValueError):
        parse_reply(json.dumps({"risk": "X", "articles": [], "reason": ""}))


def test_truncated_reply_is_an_error():
    with pytest.raises(json.JSONDecodeError):
        parse_reply('{"risk": "VI_PH')


def test_vote_takes_the_majority_and_its_rules():
    near = [Precedent("a", "VI_PHAM", ("R01",)), Precedent("b", "VI_PHAM", ("R01", "R02")), Precedent("c", "CAN_CAN_CU", ("R12",))]
    assert vote(near) == ("VI_PHAM", ["R01", "R02"])
    assert vote([]) == (None, [])


def test_articles_follow_rule_order_without_repeats():
    assert articles_of(["R12", "R01"])[:2] == ["nd-342-2025-ndcp:D4:K2", "nd-87-2026-ndcp:D70:K4:b"]


def test_body_asks_for_the_cache_and_the_schema():
    body = request_body("s", "u")
    assert body["cache_prompt"] is True and body["temperature"] == 0
    assert body["response_format"]["json_schema"]["schema"] == schema()
