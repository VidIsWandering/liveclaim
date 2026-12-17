# ViLiveClaim annotation guideline (summary)

This is an English summary of the guideline used to label ViLiveClaim. The full Vietnamese guideline (version 18, frozen before the test set was labeled) has many more worked examples and is distributed with the dataset. The guideline was versioned: each case it did not settle was decided once, written down as a new point with an example, and applied to later batches. Examples here are constructed in the style of livestream speech, not quoted from the data.

## Unit and order

The unit is a 10-minute window of one session: VAD utterances (up to about 15 s), comments and keyframes. Work in this order: layer B (catalog, product segments), layer A (claims), layer C (comments). Layer D is done on separately selected utterances.

For each utterance, answer three questions:

1. Does it assert an attribute of a product?
2. Which aspect?
3. Which risk level, under which rule?

A risk label describes the legal nature of what was said. It does not judge whether the product is good, and it is not a finding of violation. Annotators do not (and cannot) check the product's documentation.

## Layer B: catalog and product segments

- **Catalog**: the session's products in order of appearance (`P01`, `P02`, ...), with name, brand, aliases, the times the product card was pinned, and a keyframe.
- **Segment**: a continuous time range in which the seller presents one product. A pinned card that does not match the speech and the frames neither opens nor extends a segment.
- A product the seller presents that is not in the cart gets an `X` code (`X01`, `X02`, ...). Segments presenting out-of-scope products (makeup, hair care, supplements, devices) are marked out of scope.
- Size variants of one product line count as the same product.

## Layer A: claims

**A claim** asserts an attribute of a product under one of the six aspects, including when the product is only implied ("em này", "bộ này") and when it answers a viewer's question.

**Not a claim**: greetings; generic calls to action ("chốt đơn đi"); live operations ("bấm giỏ số ba"); generic praise without an attribute ("xịn lắm"); descriptions outside the six aspects (volume, color, scent, texture, how to use); negated effects ("không dành để trị mụn"). A repeated claim is labeled every time it occurs.

**Span**: the shortest stretch covering the asserting predicate and its object. Keep inside the span the degree, numbers, times, negations and conditions that decide the risk ("sau bảy ngày", "một trăm phần trăm", "chỉ trong live"); leave out fillers and calls to viewers at either end. Spans do not overlap. Adjacent effects listed together with the same aspect and level are merged; with different levels they are split.

**Aspects** (E-commerce Law, Article 24(4)):

| Code | Covers |
|---|---|
| `CONG_DUNG` | effects on the skin, how long they last, which skin conditions the product is for |
| `THANH_PHAN_AN_TOAN` | ingredients, concentrations, ingredient origin; safety, gentleness, who can use it |
| `XUAT_XU_CHUNG_NHAN` | place of manufacture, authenticity, certifications, tests, expert endorsement, rankings |
| `GIA` | price, original price, discount, price comparisons |
| `KHUYEN_MAI` | gifts, combos, vouchers, time and quantity limits |
| `BAO_HANH_DOI_TRA` | refunds, returns, warranty, guaranteed results |

**Risk level**: check in order and stop at the first match; record the rule code (the rule table, with the legal basis of each rule, is in [dataset.md](dataset.md#legal-corpus-and-risk-rules)).

1. **Violation** (`VI_PHAM`), not lawful even with documentation: R01 treating or preventing disease; R02 changing skin structure, permanent effects, anti-aging; R06b invoking specific doctors or medical facilities; R11 a presenter who says they have not used or do not understand the product.
2. **Needs evidence** (`CAN_CAN_CU`), lawful only with documentation: R03 quantified effects; R04 superlatives and comparisons; R05 origin; R06a certifications and tests; R07 absolute safety; R08 price comparisons; R09 offer limits; R10 refund and result guarantees; R12 effects beyond the basic function of the product type.
3. **No risk** (`KHONG_RUI_RO`): neutral description that needs no further proof.

Some settled cases:

- The basic function follows the generic product type, not the listing name. Any effect beyond it, even a mild one such as "soothes the skin", is R12; describing the basic function is no risk.
- Preventing, reducing or reversing aging ("chống lão hóa", "trẻ hóa da", "giảm nếp nhăn") is R02, following Annex 03-MP of Circular 06/2011.
- Removing a skin condition ("bóc tách nám", "sạch mụn" as a result) is R01; preventing or limiting acne, dark spots or melasma is R12.
- "Hoàn toàn", "lúc nào cũng" or "không bao giờ" attached to an effect is R03 (R07 for safety).
- "Nhất" between variants of one product is R04. R08 needs a concrete reference price. Tying a price to the end of the live is R09; a per-buyer cap is not.
- A claim about the product type being sold that leads straight into a call to buy counts as a claim about the segment's product.
- A generic doctor endorsement without a specific person or facility is R06a.

**Product of a span**: by default the product of the segment containing the utterance (layer B); change it when the claim clearly concerns another product. `MULTI` when the claim covers several products, `UNKNOWN` when it cannot be determined.

**Flags**: `ASR_UNREADABLE` for an utterance transcribed too badly to guess its meaning (the utterance is skipped); `ASR_ERROR` for a span with transcription errors whose meaning is still clear; `UNSURE` for a proposed label that needs a closer look in review.

## Layer C: comments

Four intents: asks for information (`HOI_THONG_TIN`), wants to buy (`Y_DINH_MUA`), doubts or complains (`NGHI_NGO_PHAN_ANH`), other (`KHAC`). A comment with several intents takes the first in the order doubts or complains > wants to buy > asks for information > other. Add the product mentioned, even implicitly, or `NONE`; assign a product only when the seller's speech makes it clear. Comments with the same text within 2 minutes of a kept one are copies and share its label.

## Layer D: reference transcripts

Keep the spoken form: numbers written as words, fillers and broken-off sentences stay. Product, brand and ingredient names are tagged to measure name recognition; names heard but not spellable are written as heard and confirmed later. A part that cannot be heard is written `[?]` and is not counted as an error.
