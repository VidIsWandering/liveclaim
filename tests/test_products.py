from liveclaim.collector.products import (
    BAG,
    HOT,
    POP,
    Product,
    parse_product_page,
    product_mentions,
)


def test_mentions_from_pop_hot_tag_and_bag_events():
    pop = {"actionType": 1, "popProduct": {"productId": "11"}}
    hot = {
        "actionType": 7,
        "atmosphereTagInfo": {"atmosphereTags": [{"productId": "22"}, {"productId": "33"}]},
        "oecLiveShoppingMessageV2": {"commerceInfo": {
            "productInfo": {"22": {"productId": "22"}},
            "popCardInfo": {"popProductId": "22"},
        }},
    }
    stock = {"actionType": 4, "productSnapShot": {"productId": "44"}}
    assert list(product_mentions(pop)) == [("11", POP)]
    assert sorted(product_mentions(hot)) == [("22", BAG), ("22", HOT), ("22", POP), ("33", HOT)]
    assert list(product_mentions(stock)) == [("44", BAG)]
    assert list(product_mentions({"actionType": 2, "cardType": 1})) == []


PAGE = (
    '<html>..."product_name":"Kem Chống Nắng Skin1004 SPF 50+ 50ml \\u0026 more","seller_id":"749",'
    '"shop_name":"Hasaki Vietnam Official","real_price":"299.000₫","sold_count":"1200",'
    '"categories":[{"category_id":"601450","level":1,"category_name":"Chăm sóc sắc đẹp & Chăm sóc cá nhân"},'
    '{"category_id":"601451","level":2,"category_name":"Dưỡng da"},'
    '{"category_id":"601452","level":3,"category_name":"Kem chống nắng cho da mặt"}],"x":1...</html>'
)


def test_parse_product_page_and_classify():
    p = parse_product_page("1732237462652422903", PAGE)
    assert p.name == "Kem Chống Nắng Skin1004 SPF 50+ 50ml & more"
    assert (p.shop_name, p.seller_id, p.price, p.sold_count) == ("Hasaki Vietnam Official", "749", "299.000₫", 1200)
    assert p.categories[1:] == ["Dưỡng da", "Kem chống nắng cho da mặt"]
    assert p.domain_class == "skincare" and p.in_domain


def test_classes_outside_skincare():
    makeup = Product("1", name="Son", categories=["Chăm sóc sắc đẹp & Chăm sóc cá nhân", "Trang điểm", "Son môi"])
    food = Product("2", name="Collagen", categories=["Thực phẩm & Đồ uống", "Thực phẩm chức năng"])
    missing = parse_product_page("3", "<html>captcha</html>")
    assert (makeup.domain_class, makeup.in_domain) == ("makeup", False)
    assert food.domain_class == "other"
    assert missing.error == "no_product_data" and missing.domain_class == "unknown"


def test_off_domain_verdicts():
    from liveclaim.collector.screening import is_off_domain

    assert not is_off_domain([])
    assert is_off_domain([0.16])  # one clearly makeup-heavy session
    assert not is_off_domain([0.6])  # one borderline session: wait for more data
    assert is_off_domain([0.6, 0.65])
    assert not is_off_domain([0.9, 0.6])


def test_security_check_page_is_marked_blocked():
    from liveclaim.collector.products import BLOCKED

    p = parse_product_page("9", "<html><head><title>Security Check</title></head></html>")
    assert p.error == BLOCKED and p.domain_class == "unknown"
