from liveclaim.t5 import HOI, KHAC, MUA, NGHI, ProductHistory, intent_of, product_at


def test_intents_follow_the_guideline_priority():
    assert intent_of("hàng fake hả shop, sao mua về khác hình") == NGHI
    assert intent_of("đã đặt 2 hộp") == MUA
    assert intent_of("Da dầu dùng được không ạ") == HOI
    assert intent_of("chào cả nhà ❤️") == KHAC


def test_keywords_and_teencode():
    assert intent_of("0 đ") == intent_of("Ôđ") == intent_of("O₫") == MUA
    assert intent_of("Hết rồi :/") == MUA and intent_of("Xả nám") == MUA
    assert intent_of("bôi mặt dc k b") == HOI and intent_of("Adap klena hay taro ạ") == HOI
    assert intent_of("gia bnhieu em") == HOI


def test_a_reaction_asked_about_is_a_question_and_reported_is_a_complaint():
    assert intent_of("dùng chung có bị kích ứng k cj") == HOI
    assert intent_of("em xài bị kích ứng rồi") == NGHI


def test_product_is_the_one_being_presented_at_the_comment():
    h = ProductHistory()
    h.add(1000, "P01")
    h.add(2000, "P01")  # no change, not kept
    h.add(5000, "P02")
    assert h.changes == [[1000, "P01"], [5000, "P02"]]
    assert product_at(h, 500) == "NONE" and product_at(h, 4999) == "P01" and product_at(h, 5000) == "P02"


def test_classifier_keeps_the_rules_complaints_only_when_asked():
    import numpy as np

    from liveclaim.t5 import IntentClassifier

    class Encoding:
        ids = (0, 5, 2)

    class Tokenizer:
        def encode(self, *texts):
            return Encoding()

    class Session:  # always says HOI_THONG_TIN
        def run(self, _, feeds):
            return [np.tile([[5.0, 0.0, 0.0, 0.0]], (feeds["input_ids"].shape[0], 1))]

    c = IntentClassifier.__new__(IntentClassifier)
    c.tokenizer, c.session, c.context, c.pad, c.intents = Tokenizer(), Session(), False, 1, [HOI, MUA, NGHI, KHAC]
    texts = ["hàng fake hả shop, sao mua về khác hình", "giá bao nhiêu"]
    assert c.classify(texts) == [NGHI, HOI]
    assert c.classify(texts, rules=False) == [HOI, HOI]
