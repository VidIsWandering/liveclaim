import json

from liveclaim.alerts import MEDIUM_COUNT, AlertRules, judge


def claim(i, risk, end_ms, text="kem này tốt", product="P01"):
    return judge({"claim_id": f"c{i}", "session_id": "s", "utterance_id": f"u{i}", "text": text, "risk": risk,
                  "product": product, "start_ms": end_ms - 1000, "end_ms": end_ms, "emitted_ms": 5})


def test_judge_keeps_t2_risk_and_adds_rules_with_their_basis():
    v = judge({"text": "trị mụn dứt điểm", "risk": "CAN_CAN_CU"})
    assert v["risk"] == "CAN_CAN_CU" and v["rules"] == ["R01"] and "NĐ 342/2025" in v["basis"][0]


def test_one_violation_is_a_high_alert_and_a_repeat_is_not():
    rules = AlertRules()
    first = rules.on_claim(claim(1, "VI_PHAM", 10_000))
    assert first[0]["kind"] == "HIGH" and first[0]["claim_ids"] == ["c1"]
    assert rules.on_claim(claim(2, "VI_PHAM", 60_000)) == []
    assert rules.on_claim(claim(3, "VI_PHAM", 400_000))[0]["kind"] == "HIGH"


def test_other_wording_with_no_rule_is_still_a_repeat():
    rules = AlertRules()
    assert rules.on_claim(claim(1, "VI_PHAM", 10_000, text="ẩn còn ai hổng có mụn"))
    assert rules.on_claim(claim(2, "VI_PHAM", 10_000, text="có một mụn nào hết trơn")) == []


def test_a_different_rule_is_a_new_high_alert():
    rules = AlertRules()
    assert rules.on_claim(claim(1, "VI_PHAM", 10_000))
    assert rules.on_claim(claim(2, "VI_PHAM", 11_000, text="trị mụn dứt điểm"))


def test_a_different_product_is_a_new_high_alert():
    rules = AlertRules()
    rules.on_claim(claim(1, "VI_PHAM", 10_000))
    assert rules.on_claim(claim(2, "VI_PHAM", 11_000, product="P02"))


def test_medium_needs_three_claims_on_one_product_in_ten_minutes():
    rules = AlertRules()
    assert rules.on_claim(claim(1, "CAN_CAN_CU", 10_000)) == []
    assert rules.on_claim(claim(2, "CAN_CAN_CU", 20_000, product="P02")) == []
    assert rules.on_claim(claim(3, "CAN_CAN_CU", 30_000)) == []
    alerts = rules.on_claim(claim(4, "CAN_CAN_CU", 40_000))
    assert alerts[0]["kind"] == "MEDIUM" and alerts[0]["claim_ids"] == ["c1", "c3", "c4"]
    assert rules.on_claim(claim(5, "CAN_CAN_CU", 50_000)) == []


def test_old_claims_leave_the_medium_window():
    rules = AlertRules()
    for i in range(MEDIUM_COUNT - 1):
        rules.on_claim(claim(i, "CAN_CAN_CU", 1000 + i))
    assert rules.on_claim(claim(9, "CAN_CAN_CU", 700_000)) == []


def test_no_product_and_no_risk_never_alert():
    rules = AlertRules()
    for i in range(5):
        assert rules.on_claim(claim(i, "CAN_CAN_CU", 1000 * i, product="NONE")) == []
        assert rules.on_claim(claim(i, "KHONG_RUI_RO", 1000 * i)) == []


def test_state_survives_json():
    a = AlertRules()
    a.on_claim(claim(1, "VI_PHAM", 10_000))
    a.on_claim(claim(2, "CAN_CAN_CU", 10_000))
    b = AlertRules(json.loads(json.dumps(a.state())))
    assert b.on_claim(claim(3, "VI_PHAM", 20_000)) == []
    assert b.recent == a.recent


def test_alert_ids_do_not_change_on_replay():
    a = AlertRules().on_claim(claim(1, "VI_PHAM", 10_000))
    b = AlertRules().on_claim(claim(1, "VI_PHAM", 10_000))
    assert a[0]["alert_id"] == b[0]["alert_id"]


def signal(i, t_ms, intent="NGHI_NGO_PHAN_ANH", product="P01"):
    return {"comment_id": f"s:{i}", "session_id": "s", "t_ms": t_ms, "text": f"hàng fake {i}", "intent": intent,
            "product": product, "emitted_ms": 5}


def test_audience_needs_five_doubts_on_one_product_in_five_minutes():
    a = AlertRules()
    assert [a.on_signal(signal(i, i * 10_000)) for i in range(4)] == [[], [], [], []]
    assert a.on_signal(signal(9, 50_000, product="P02")) == []
    out = a.on_signal(signal(4, 60_000))
    assert len(out) == 1 and out[0]["kind"] == "AUDIENCE" and out[0]["claim_ids"] == [f"s:{i}" for i in range(5)]
    assert a.on_signal(signal(5, 70_000)) == []  # once per product in the window


def test_audience_ignores_other_intents_no_product_and_old_comments():
    a = AlertRules()
    for i in range(5):
        assert a.on_signal(signal(i, i, intent="HOI_THONG_TIN")) == []
        assert a.on_signal(signal(10 + i, i, product="NONE")) == []
    for i in range(4):
        a.on_signal(signal(20 + i, i))
    assert a.on_signal(signal(30, 400_000)) == []  # the first four left the window
    b = AlertRules(json.loads(json.dumps(a.state())))
    assert b.doubts == a.doubts
