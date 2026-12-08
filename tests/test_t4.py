import json

import pytest

from liveclaim.legal import load_chunks
from liveclaim.t4 import (
    PREFIX_IDS,
    SIGNS,
    Precedent,
    articles_of,
    check_reason,
    combine,
    parse_reply,
    plain_reason,
    request_body,
    schema,
    system_prompt,
    template_reason,
    user_prompt,
    vote,
)


def test_every_prefix_article_is_in_the_corpus_verbatim():
    chunks = {c.id: c for c in load_chunks()}
    assert all(i in chunks for i in PREFIX_IDS)
    assert chunks["nd-342-2025-ndcp:D4:K2"].text in system_prompt(chunks)


def test_the_model_answers_only_an_explanation():
    assert list(schema()["properties"]) == ["reason"]


def test_prompt_gives_the_level_the_basis_and_reasons_of_the_same_level():
    near = [Precedent("hết mụn", "VI_PHAM", ("R01",), 0.9, "label", "Hết mụn là kết quả điều trị."),
            Precedent("trắng da", "CAN_CAN_CU", ("R12",), 0.9, "label", "Không dùng lý do này."),
            Precedent("không lý do", "VI_PHAM", ("R01",), 0.9)]
    text = user_prompt("trị mụn", "CONG_DUNG", "P01", "VI_PHAM", ["342/2025/NĐ-CP Điều 4 khoản 2: ..."], near)
    assert '"trị mụn"' in text and "có dấu hiệu vi phạm" in text and "Điều 4 khoản 2" in text and "P01" in text
    assert "Hết mụn là kết quả điều trị." in text and "Không dùng lý do này" not in text


def test_prompt_without_basis_precedents_or_product():
    text = user_prompt("x", "GIA", None, "CAN_CAN_CU", [], [])
    assert "chưa có căn cứ cụ thể" in text and "chưa rõ" in text and "(không có)" in text


def test_signs_only_for_rules_of_the_assessed_level():
    text = user_prompt("mờ thâm", "CONG_DUNG", "P01", "CAN_CAN_CU", [], [], ["R01", "R12"])
    assert "vượt chức năng cơ bản" in text and "điều trị" not in text
    assert "Không nói \"thuốc\"" in text
    assert "(không có)" in user_prompt("trị mụn", "CONG_DUNG", "P01", "VI_PHAM", [], [], ["R12"]).split("CĂN CỨ")[0]


def test_examples_lose_rule_codes_and_guideline_versions():
    assert plain_reason("Giảm viêm sưng: R01 (v2). | Chốt sau: x") == "Giảm viêm sưng: dấu hiệu điều trị."
    assert plain_reason("Kiềm dầu là R12 theo HD2.4 v2.") == "Kiềm dầu là công dụng vượt chức năng cơ bản."


def test_reply_gives_the_reason():
    assert parse_reply(json.dumps({"reason": " có dấu hiệu "})) == "có dấu hiệu"


def test_empty_or_truncated_reply_is_an_error():
    with pytest.raises(ValueError):
        parse_reply(json.dumps({"reason": "  "}))
    with pytest.raises(json.JSONDecodeError):
        parse_reply('{"reason": "có dấ')


def test_the_higher_level_wins_but_a_violation_needs_the_vote():
    assert combine("CAN_CAN_CU", "VI_PHAM") == "VI_PHAM"
    assert combine("VI_PHAM", "VI_PHAM") == "VI_PHAM"
    assert combine("VI_PHAM", "KHONG_RUI_RO") == "CAN_CAN_CU"
    assert combine("VI_PHAM", "CAN_CAN_CU") == "CAN_CAN_CU"
    assert combine("KHONG_RUI_RO", "CAN_CAN_CU") == "CAN_CAN_CU"
    assert combine("CAN_CAN_CU", "KHONG_RUI_RO") == "CAN_CAN_CU"
    assert combine(None, "KHONG_RUI_RO") == "KHONG_RUI_RO"
    assert combine("VI_PHAM", None) == "VI_PHAM"  # no precedents to disagree
    assert combine(None, None) == "CAN_CAN_CU"


def test_template_names_the_nearest_precedent():
    assert '"hết mụn"' in template_reason("VI_PHAM", [Precedent("hết mụn", "VI_PHAM", ())])
    assert "vi phạm" in template_reason("VI_PHAM", [])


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


def test_check_reason_cuts_a_stated_verdict():
    said = "Lời nói mô tả quà tặng, không gây hiểu nhầm, không vi phạm quy định quảng cáo."
    assert check_reason(said, "tặng thêm một chai", "KHONG_RUI_RO") == "Lời nói mô tả quà tặng, không gây hiểu nhầm."
    kept = "Từ ngữ 'trị mụn' có dấu hiệu vi phạm vì gán công dụng điều trị."
    assert check_reason(kept, "trị mụn luôn", "VI_PHAM") == kept
    with pytest.raises(ValueError):
        check_reason("Không vi phạm quy định quảng cáo.", "tặng thêm một chai", "KHONG_RUI_RO")


def test_check_reason_rejects_a_copy_of_the_claim_or_the_guide():
    with pytest.raises(ValueError):
        check_reason("nốt gươm của mụn", "nốt gươm của mụn", "VI_PHAM")
    with pytest.raises(ValueError):
        check_reason(SIGNS["R01"], "gom cồi mụn", "VI_PHAM")
