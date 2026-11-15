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


def test_guideline_v3_decisions():
    # Phụ lục 03-MP rejects preventing, reducing or reversing aging: R02; appearance wording stays R12.
    assert "R02" in rules_of("hỗ trợ chẻ hoá da và giảm thiểu những cái nếp nhăn")
    assert "R02" in rules_of("kem chống lão hóa cho da")
    assert "R02" in rules_of("giúp cho da săn chắc da trẻ hóa da luôn")
    assert rules_of("giúp da trông trẻ hơn") == {"R12"}
    assert rules_of("làm mờ nếp nhăn") == {"R12"}
    # Removing a listed condition is R01; removing blackheads is cleansing.
    assert "R01" in rules_of("nó bốc tách nám trên cái bề mặt da")
    assert "R01" not in rules_of("giúp loại bỏ mụn đầu đen")
    # "hoàn toàn" is 100% of an effect (R03) or absolute safety (R07); instant whitening is R03.
    assert "R03" in rules_of("nó phục hồi hoàn toàn trên cái bề mặt da")
    assert "R03" in rules_of("mấy chị xài tới đâu thì cái da của mình nó sáng tới đó")
    assert "R07" in rules_of("da của mình nó sẽ hoàn toàn không bị mỏng đỏ")
    # Recovery and renewal stay R12 (these two cues were lost behind a comment in v3).
    assert rules_of("phục hồi da sau treatment") == {"R12"}
    assert rules_of("tái tạo da mới") == {"R12"}


def test_guideline_v4_decisions():
    # Pushing acne out and drying a pimple head heal the pimple ("làm lành mụn", Phụ lục 03-MP): R01.
    assert "R01" in rules_of("nó sẽ đẩy những cái mụn ẩn lên")
    assert "R01" in rules_of("nó gom cái còi mụn lại và nó sẽ làm khô cái còi mụn")
    assert "R01" not in rules_of("em này không bị đẩy mụn nha")
    # Preventing acne or its return is R12: the annex lists treating and healing acne, not preventing it.
    assert rules_of("giúp da hạn chế vấn đề mụn bị tái lại") == {"R12"}


def test_guideline_v5_decisions():
    # The end of the live is a stated time limit, like "chỉ trong live": R09.
    assert rules_of("xuống live là hết giá tốt nha") == {"R09"}
    assert "R09" in rules_of("tắt live thì không còn ưu đãi này")
    # Melasma is not in Phụ lục 03-MP, so reducing dark spots and melasma stays R12.
    assert rules_of("giảm thâm nám") == {"R12"}


def test_guideline_v6_decisions():
    # "Không bao giờ" with an effect is absolute like "hoàn toàn": R03; with safety: R07.
    assert "R03" in rules_of("bôi tới ba lớp không bao giờ vân vẹt")
    assert "R03" in rules_of("cho vào nước không bao giờ trôi")
    assert "R07" in rules_of("da nhạy cảm dùng không bao giờ bị kích ứng")
    # A feel on the skin stays a description.
    assert "R03" not in rules_of("thấm nhanh không bao giờ dính")


def test_guideline_v7_decisions():
    # A potency comparison with a number claims efficacy: R03; without a number it is not R03.
    assert "R03" in rules_of("retinal nó mạnh hơn retinol mười một lần")
    assert "R03" not in rules_of("đẹp nhanh hơn retinol")
    # A countdown to the end of the code, or a gift only inside the live, is a stated time limit: R09.
    assert "R09" in rules_of("năm giây nữa là hết mã nha")
    assert "R09" in rules_of("ngoài live không có quà đâu")
    assert "R09" not in rules_of("năm giây nữa qua kem body")
    # Pigment and bacteria are not in Phụ lục 03-MP: R12, while "kháng viêm" stays R01.
    assert rules_of("ức chế melanin") == {"R12"}
    assert rules_of("hỗ trợ kháng khuẩn") == {"R12"}
    assert "R01" in rules_of("kháng khuẩn kháng viêm")


def test_guideline_v8_decisions():
    # "Giá chưa từng có" means the lowest price ever, like "rẻ nhất": R08.
    assert "R08" in rules_of("giá chưa từng có luôn cả nhà")
    # "Lớn nhất" about the sale event is an absolute claim: R04; a size word alone is not.
    assert "R04" in rules_of("ngày sao đôi là ngày sao đôi lớn nhất trong năm")
    assert "R04" not in rules_of("hũ lớn nhất có cây thông")
    # "Chống già" is "chống lão hóa": R02.
    assert "R02" in rules_of("chống nắng là chống già đấy mọi người ơi")


def test_guideline_v9_decisions():
    # Stimulating collagen is a physiological change: R02; naming the ingredient is not.
    assert "R02" in rules_of("nó sẽ thúc đẩy cái sự sản sinh collagen dưới biểu bì")
    assert "R02" not in rules_of("có collagen peptide nha mọi người")
    # An export record implies a foreign quality standard: R06a, not R05.
    found = rules_of("dòng rửa mặt này xuất khẩu vào được thị trường nhật bản")
    assert "R06a" in found and "R05" not in found


def test_guideline_v10_decisions():
    # An effect promised to last after the user stops is a permanent effect: R02.
    assert "R02" in rules_of("ngưng kem rồi da cũng không bị thâm nám trở lại")
    assert "R02" not in rules_of("giúp ngừa thâm sạm tái đi tái lại")
    # "Triệt để" with acne means "dứt điểm": R01; "xử lý" alone is not a cue.
    assert "R01" in rules_of("nó giúp xử lý triệt để các nốt mụn viêm")
    assert "R01" not in rules_of("nó giúp xử lý các nốt mụn")
    # "Không hề" is absolute like "không bao giờ": R07 for safety, R03 for an effect.
    assert "R07" in rules_of("không hề gây khó chịu cũng không hề gây khô căng da")
    assert "R07" not in rules_of("không bị khô căng da nha")
    assert "R03" in rules_of("kem này không hề trôi luôn")


def test_guideline_v12_decisions():
    # Bare "hết" with a listed condition is a cure like "khỏi": R01; sạm and tàn nhang join the list.
    assert "R01" in rules_of("hết nám hết xạm hết tàn nhang")
    assert "R01" in rules_of("khi các chị sử dụng á thì các chị hết mụn")
    assert "R01" in rules_of("đánh bay tàn nhang luôn")
    assert "R01" not in rules_of("chậm tay là hết hàng nha")
    assert "R01" not in rules_of("dùng một tuần chưa hết mụn đâu")
    # Stopping sweat is rejected for deodorants (Phụ lục 03-MP): R02; reducing it is the basic function.
    assert "R02" in rules_of("xài vô là dừng tiết mồ hôi luôn")
    assert "R02" not in rules_of("hỗ trợ kiểm soát tiết mồ hôi tốt")


def test_guideline_v13_decisions():
    # "Lúc nào cũng" with an effect is absolute like "không bao giờ": R03, even for a basic function.
    assert "R03" in rules_of("lúc nào cái da mình cũng được căng bóng hết trơn")
    assert "R03" in rules_of("lúc nào nó cũng được mềm mịn")
    assert "R03" not in rules_of("lúc nào cũng dùng được nha")
    # Pushing melasma out and taking the acne core out remove the condition: R01; pigment stays R12.
    assert "R01" in rules_of("cho nó đẩy sạch ra nám")
    assert "R01" in rules_of("nó đẩy nám sạm tàn nhang màu đen")
    assert "R01" in rules_of("lấy cùi mụn ra")
    assert "R01" not in rules_of("nó đẩy sắc tố cực kỳ hay")
    # "Hỗ trợ" with a condition and no cue is "dành cho" (R12); a rash is irritation, so "hết" is no R01 cue.
    assert "R01" not in rules_of("sưng đỏ đầu trắng con này đều hỗ trợ cho em")
    assert "R01" not in rules_of("chỉ mẩn li ti thôi vô kem một cái là nó hết rồi")


def test_guideline_v14_decisions():
    # "Sạch mụn" as a result means "hết mụn": R01; cleaning blackheads is "làm sạch nhân mụn", R12.
    assert "R01" in rules_of("càng rửa càng sáng càng rửa càng sạch mụn")
    assert "R01" not in rules_of("sạch mụn cám mụn đầu đen dám cam kết")
    assert "R01" not in rules_of("sạch mụn cá mụn đầu đen")
    assert "R01" not in rules_of("giúp làm sạch mụn trên da")


def test_guideline_v15_decisions():
    # Q1: blackheads with any R01 verb are cleansing (R12); with a listed R01 condition they stay R01.
    assert "R01" not in rules_of("loại bỏ mụn đầu đen mụn cám")
    assert "R01" in rules_of("loại bỏ nám tàn nhang mụn ẩn")
    # Q2: the import label as authenticity reassurance.
    assert "R05" in rules_of("có tem chống hàng giả nhãn phụ tiếng việt đầy đủ thông tin")
    # Q3: new absolute cues, and two that are not absolute.
    assert "R03" in rules_of("bảo vệ trọn vẹn hành trình của mình")
    assert "R03" in rules_of("không thể nào bị nước rửa trôi")
    assert "R04" in rules_of("đạt được hiệu quả tối ưu")
    assert "R07" in rules_of("không kích ứng một chút nào")
    assert "R07" not in rules_of("đảm bảo không chì không corticoid")
    assert "R07" not in rules_of("hầu hết tất cả làn da đều dùng được")
    assert "R07" in rules_of("tất cả làn da đều dùng được")
    # Q6: "như trên live này" is a time limit.
    assert "R09" in rules_of("không còn deal xinh như trên live này đâu")
    # Q8: any body area, said alone.
    assert "R07" in rules_of("vùng da nào cũng được hết")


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
