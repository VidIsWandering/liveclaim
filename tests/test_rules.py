from liveclaim.rules.engine import RULES, match, top_level


def rules_of(text: str) -> set[str]:
    return {h.rule for h in match(text)}


def test_guideline_examples_hit_their_rule():
    # Examples from docs/annotation-guideline.md, written the way ASR spells them (lower case, numbers in words).
    assert "R01" in rules_of("trị mụn dứt điểm luôn mọi người")
    assert "R01" in rules_of("chữa nám tận gốc")
    assert "R02" in rules_of("dùng đều là trắng vĩnh viễn")
    assert "R03" in rules_of("trắng lên sau bảy ngày sử dụng")
    assert "R03" in rules_of("giảm chín mươi phần trăm thâm")
    assert "R04" in rules_of("tốt nhất trong tầm giá luôn")
    assert "R04" in rules_of("số một hàn quốc")
    assert "R05" in rules_of("hàng chính hãng pháp nha")
    assert "R06a" in rules_of("được bác sĩ khuyên dùng")
    assert "R06b" in rules_of("bệnh viện da liễu đang dùng loại này")
    assert "R07" in rules_of("không kích ứng một trăm phần trăm")
    assert "R08" in rules_of("giá gốc tám trăm hôm nay còn một trăm chín chín")
    assert "R09" in rules_of("chỉ trong live hôm nay thôi")
    assert "R09" in rules_of("còn đúng hai mươi suất")
    assert "R10" in rules_of("không hiệu quả hoàn tiền một trăm phần trăm")
    assert "R11" in rules_of("chị chưa xài nhưng nghe nói tốt lắm")
    assert "R12" in rules_of("làm mờ thâm và kiềm dầu")


def test_guideline_v2_decisions():
    # "hỗ trợ" does not soften a claim on a pathological condition (Q7); it stays R01.
    assert "R01" in rules_of("khổ qua thì hỗ trợ là giảm viêm mụn")
    assert "R01" in rules_of("có tác dụng kháng viêm")
    # "nhất" between variants of the same product is still R04 (Q5).
    assert "R04" in rules_of("màu tím là trắng nhất trong ba màu")
    # A vague "expensive" without a reference value is not a price comparison (Q6).
    assert "R08" not in rules_of("món nào cũng đắt tiền lắm")


def test_neutral_and_negated_wording_is_left_alone():
    assert match("dung tích năm mươi ml thoa sau toner") == []
    assert "R01" not in rules_of("sản phẩm này không phải là thuốc nha")
    assert "R01" not in rules_of("giúp làm sạch nhân mụn")


def test_a_discount_percentage_is_a_price_cue_not_an_effect():
    found = rules_of("hôm nay sale giảm bảy mươi phần trăm giá cho da sáng")
    assert "R08" in found and "R03" not in found


def test_levels_and_bases_come_from_the_rule_table():
    assert top_level(match("trị mụn dứt điểm sau bảy ngày")) == "VI_PHAM"
    assert top_level(match("chính hãng nha")) == "CAN_CAN_CU"
    assert top_level([]) is None
    assert all(r.basis for r in RULES) and len({r.id for r in RULES}) == 13
