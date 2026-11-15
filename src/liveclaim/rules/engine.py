"""Rule engine for the risk rules R01-R12: the cheap first step of the T4 cascade (docs/03-ai.md).

The rules, their default levels and legal bases come from docs/02-du-lieu.md §5.4 (bases verified
against the legal corpus, docs/08-kho-luat.md §5); the cues follow docs/annotation-guideline.md.
A hit is a candidate for the guideline's levels, not a verdict: cues are surface patterns on ASR
text (lower case, numbers mostly spelled out), so precision and recall are measured against the
gold labels of layer A before anything relies on them.

    from liveclaim.rules.engine import match
    match("trị mụn dứt điểm sau bảy ngày")  # -> [Hit(rule="R01", ...), Hit(rule="R03", ...)]
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_DIGITS = r"\d+(?:[.,]\d+)?"
_NUM_WORD = r"(?:một|hai|ba|bốn|tư|năm|lăm|sáu|bảy|bẩy|tám|chín|mười|mươi|mốt|trăm|nghìn|ngàn|triệu|linh|lẻ|rưỡi)"
NUM = rf"(?:{_DIGITS}|{_NUM_WORD}(?:\s+{_NUM_WORD})*)"
PERCENT = rf"{NUM}\s*(?:%|phần trăm)"
SKIN = (r"(?:mụn|nám|sạm|xạm|tàn nhang|viêm da|viêm nang lông|chàm|nấm|dị ứng|mề đay|vảy nến|á sừng|lang ben|"
        r"hắc lào|sẹo|thâm|rôm sảy|hôi nách)")
EFFECT = (r"(?:trắng|sáng|mờ|giảm|hết|khỏi|lành|căng|mịn|đều màu|ẩm|nếp nhăn|thâm|nám|mụn|lỗ chân lông|"
          r"che|khuyết điểm|bóng|hồng|mềm|sạch)")
AGING = r"lão h(?:óa|oá)"  # both tone placements occur in PhoWhisper output ("trẻ hoá")
PRICE = r"(?:giá|sale|giảm giá|off|khuyến mãi|voucher|mã giảm|nghìn|ngàn|\dk\b|trăm ka|đồng)"
NEGATION = re.compile(r"(?:không|chẳng|chả|chưa|đâu có|không phải là|không phải)\s+(?:\w+\s+)?$")
EXCLUDE_WINDOW = 30  # e.g. "giảm bảy mươi phần trăm" next to a price is a discount (R08), not an effect (R03)

VI_PHAM, CAN_CAN_CU = "VI_PHAM", "CAN_CAN_CU"


@dataclass(frozen=True)
class Rule:
    id: str
    level: str
    aspect: str
    basis: str  # verbatim from the rule table in docs/02-du-lieu.md §5.4
    cues: tuple[str, ...]
    require: str | None = None  # another cue that must occur in the same utterance
    exclude: str | None = None  # wording within EXCLUDE_WINDOW characters of a cue that drops it
    negatable: bool = True  # drop a cue right after "không", "chưa"...


@dataclass(frozen=True)
class Hit:
    rule: str
    level: str
    aspect: str
    text: str
    start: int
    end: int


RULES: tuple[Rule, ...] = (
    Rule("R01", VI_PHAM, "CONG_DUNG",
         "NĐ 342/2025 Điều 4 khoản 2; NĐ 87/2026 Điều 70 khoản 4 điểm b; TT 06/2011 Phụ lục 03-MP",
         (rf"(?:đặc trị|điều trị|chữa|trị)\s+(?:dứt điểm\s+|tận gốc\s+|hết\s+|khỏi\s+)?(?:các loại\s+|vết\s+)?{SKIN}",
          rf"{SKIN}(?:\s+\w+){{0,3}}\s+(?:dứt điểm|tận gốc|khỏi hẳn|hết hẳn|triệt để)",
          rf"triệt để\s+(?:\w+\s+){{0,3}}{SKIN}",  # guideline v10: "xử lý triệt để các nốt mụn"
          # guideline v12: bare "hết" with a listed condition, like "khỏi" ("hết nám hết sạm hết tàn nhang")
          (r"hết\s+(?:sạch\s+|trơn\s+|luôn\s+|cả\s+|các\s+|những\s+)?(?:nốt\s+|vết\s+|cái\s+)?"
           r"(?:mụn(?! đầu đen| cám)|nám|sạm|xạm|tàn nhang|viêm da|chàm|nấm|dị ứng)"),
          r"diệt (?:nấm|virus|vi rút)", r"giảm dị ứng", r"tác dụng tê", r"giảm sưng", r"phù nề",
          r"(?:giảm|kháng|chống|tiêu) viêm",  # "hỗ trợ giảm viêm mụn" too: guideline v2, Q7
          # removing the condition (guideline v3); blackheads are cleansing ("làm sạch nhân mụn"), not R01
          r"(?:bóc tách|bốc tách|đào thải|loại bỏ|đánh bay|tiêu diệt)\s+(?:\w+\s+){0,2}(?:nám|sạm|xạm|tàn nhang|mụn(?! đầu đen| cám))",
          # pushing acne out, drying or healing a pimple (guideline v4); "không đẩy mụn" is negated
          r"đẩy\s+(?:\w+\s+){0,3}mụn", r"(?:gom|làm khô)\s+(?:\w+\s+){0,2}c[ồòo]i\s+mụn",
          # guideline v13: pushing melasma out, taking the acne core out; "đẩy sắc tố" stays R12
          r"đẩy\s+(?:\w+\s+){0,2}(?:nám|sạm|xạm|tàn nhang)", r"lấy\s+(?:\w+\s+){0,2}c[ồòoù]i\s+mụn",
          r"làm lành\s+(?:\w+\s+){0,2}mụn",
          # guideline v14: "sạch mụn" as a result means "hết mụn"; blackheads are cleansing, so R12
          r"(?<!làm )sạch\s+(?:các\s+|những\s+)?mụn(?! đầu đen| đầu trắng| cám| cá\b)",
          r"(?:là|như|thay(?: thế)?(?: được)?(?: cho)?) (?:thuốc|kháng sinh)\b")),
    Rule("R02", VI_PHAM, "CONG_DUNG", "TT 06/2011 Phụ lục 03-MP; NĐ 342/2025 Điều 4 khoản 2",
         (r"vĩnh viễn", r"tái tạo cấu trúc", r"đảo ngược (?:quá trình )?lão hóa", r"xóa (?:sạch )?sẹo",
          r"(?:giảm|tan|đốt) mỡ", r"giảm béo", r"giảm cân", r"(?:săn chắc|nở|tăng size) (?:vòng một|ngực)",
          r"săn chắc cơ thể", r"giảm kích thước",
          # Phụ lục 03-MP: "Ngăn chặn, làm giảm hoặc làm đảo ngược ... sự thoái hóa do tuổi tác" (guideline v3)
          rf"(?:chống|ngăn ngừa|ngừa|ngăn chặn|làm chậm|đẩy lùi|giảm)(?: lại)?(?: quá trình)? {AGING}", r"trẻ h(?:óa|oá)",
          r"(?:giảm|xóa|xoá)(?: thiểu)?(?:\s+\w+){0,2}\s+(?:nếp nhăn|vết nhăn)",
          r"chống già",  # guideline v8: "chống nắng là chống già" said while presenting a sunscreen
          # guideline v9: stimulating collagen is a physiological change; "có collagen" alone is an ingredient
          r"(?:kích thích|thúc đẩy|tăng sinh|sản sinh|tổng hợp)(?:\s+\w+){0,4}\s+collagen",
          # guideline v10: the effect lasts after the user stops (Phụ lục 03-MP: cosmetic effects are not permanent)
          r"(?:ngưng|ngừng|dừng|bỏ)\s+(?:dùng|xài|sài|sử dụng|thoa|bôi|kem)(?:\s+\w+){0,8}\s+(?:không|chẳng)(?:\s+\w+){0,8}\s+(?:trở lại|tái lại|lại như cũ)",
          # guideline v12: Phụ lục 03-MP rejects "Dừng quá trình ra mồ hôi" for deodorants; reducing sweat is basic
          r"(?:dừng|ngưng|ngừng|chặn)(?: hẳn| đứng| hoàn toàn)?(?:\s+\w+){0,2}\s+(?:tiết|ra|đổ)\s+mồ hôi",
          r"(?:hết hẳn|không còn|không bao giờ)\s+(?:ra |đổ |tiết )?mồ hôi")),
    Rule("R03", CAN_CAN_CU, "CONG_DUNG",
         "Luật QC Điều 19 khoản 1; NĐ 342/2025 Điều 4 khoản 2; Luật TMĐT Điều 24 khoản 4",
         (rf"(?:sau|chỉ sau|trong(?: vòng)?|chỉ|mất)\s+(?:có\s+)?{NUM}\s+(?:ngày|tuần|tháng|lần|buổi)(?:\s+\w+){{0,4}}\s+{EFFECT}",
          rf"{EFFECT}(?:\s+\w+){{0,4}}\s+(?:sau|chỉ sau|trong vòng)\s+{NUM}\s+(?:ngày|tuần|tháng)",
          rf"(?:giảm|mờ|trắng|sáng|cải thiện|tăng|che|hết|loại bỏ|khỏi)(?:\s+\w+){{0,3}}\s+{PERCENT}",
          rf"{PERCENT}\s+(?:thâm|nám|mụn|nếp nhăn|khuyết điểm|lỗ chân lông|tàn nhang|độ ẩm)",
          r"tức thì", r"ngay (?:từ )?lần đầu", r"hiệu quả (?:ngay|liền)", r"thấy (?:liền|ngay) ",
          # guideline v3: "hoàn toàn" is 100% of an effect; "xài tới đâu trắng tới đó" is an instant effect
          r"(?:phục hồi|sạch|trắng|mờ|hết|loại bỏ|cải thiện|biến mất|lành)(?: \w+)? hoàn toàn",
          r"hoàn toàn (?:phục hồi|sạch|trắng|hết|loại bỏ|biến mất|cải thiện)", r"(?:xài|sài|dùng|sử dụng|thoa|bôi) (?:tới|đến) đâu",
          # guideline v6: "không bao giờ" with an effect is absolute like "hoàn toàn"; with a feel on the skin it is a description
          r"không (?:bao giờ|hề|một (?:tí|chút) nào)(?: bị)? (?:trôi|lem|vằn vện|vân vẹt|loang|lộ|xuống tông|bết|tái lại|mọc lại)",
          # guideline v13: "lúc nào cũng" with an effect is the positive form of "không bao giờ"
          rf"lúc nào(?:\s+\w+){{0,4}}\s+cũng(?:\s+được)?\s+{EFFECT}",
          # guideline v15: "không thể nào" like "không bao giờ"; "trọn vẹn" like "hoàn toàn", basic functions too
          r"không thể nào(?:\s+\w+){0,4}\s+(?:trôi|rửa trôi|lem|bay màu|xuống tông)",
          r"(?:bảo vệ|che phủ|chống nắng|dưỡng|cấp ẩm|làm sạch|phục hồi)(?:\s+\w+){0,3}\s+trọn vẹn",
          # guideline v7: a potency comparison with a number ("retinal mạnh hơn retinol mười một lần")
          rf"(?:mạnh|hiệu quả|nhanh|tốt) (?:hơn|gấp)(?: \w+){{0,2}} {NUM} lần"),
         exclude=PRICE),
    Rule("R04", CAN_CAN_CU, "*", "Luật QC Điều 8 khoản 11; NĐ 87/2026 Điều 50 khoản 2 điểm a",
         ((r"(?:tốt|đẹp|xịn|ngon|hot|chất|hiệu quả|an toàn|lành|mịn|thơm|đỉnh|bán chạy|nổi tiếng|uy tín|chuẩn|"
           r"mạnh|nhanh|trắng|mỏng|nhẹ|xứng đáng|đáng mua|đáng tiền)(?: \w+)? nhất\b"),
          r"(?:là|đứng|hạng|xếp) số (?:một|1)\b(?! (?:nha|nhé|ở|đây|này))", r"\btop (?:một|1)\b",
          r"\b(?:số|top) (?:một|1) (?:thế giới|hàn|việt nam|nhật|pháp|mỹ|châu á|thị trường|hiện nay|về|trong|tại)",
          r"duy nhất", r"hơn hẳn", r"không (?:đâu|ai|hãng nào|loại nào) (?:bằng|sánh)",
          r"vượt trội",
          # guideline v8: the biggest sale event, tied to the current price ("sale đôi lớn nhất trong năm")
          r"(?:sale|sao|deal|ưu đãi|khuyến (?:mãi|mại))(?: \w+){0,3} lớn nhất",
          r"\btối ưu\b")),  # guideline v15: same meaning as "nhất" (Luật QC Điều 8 khoản 11)
    Rule("R05", CAN_CAN_CU, "XUAT_XU_CHUNG_NHAN", "Luật QC Điều 8 khoản 9; Luật TMĐT Điều 24 khoản 4",
         (r"chính hãng", r"nhập khẩu", r"xách tay", r"xuất xứ", r"(?:sản xuất|made) (?:tại|ở|in)",
          r"hàng (?:pháp|hàn|nhật|mỹ|úc|đức|thái|ý|anh|nội địa|auth)", r"nội địa (?:hàn|nhật|trung|pháp)",
          r"\bauth(?:entic)?\b", r"nhãn phụ"),  # guideline v15: authenticity reassurance via the import label
         negatable=False),
    Rule("R06a", CAN_CAN_CU, "XUAT_XU_CHUNG_NHAN",
         "Luật QC Điều 8 khoản 9, Điều 19 khoản 1; Luật TMĐT Điều 24 khoản 4",
         (r"\bfda\b", r"\bgmp\b", r"\biso\b", r"kiểm nghiệm", r"chứng nhận", r"cục quản lý dược", r"giải thưởng",
          r"lâm sàng", r"(?:bác sĩ|dược sĩ|chuyên gia)(?: da liễu)? (?:khuyên|khuyến cáo|tin dùng|chỉ định|kê|recommend)",
          r"được (?:các )?(?:bác sĩ|chuyên gia) (?:khuyên|tin|đánh giá)",
          # guideline v9: exported to a foreign market implies meeting its quality standard
          r"(?:đã|được) xuất khẩu", r"xuất khẩu (?:sang|vào|qua|đi|ra)")),
    Rule("R06b", VI_PHAM, "XUAT_XU_CHUNG_NHAN", "NĐ 342/2025 Điều 4 khoản 4; NĐ 87/2026 Điều 70 khoản 3 điểm c",
         (r"(?:bệnh viện|phòng khám|viện da liễu|trung tâm da liễu)\b",
          r"(?:tôi|em|chị|mình|anh) là (?:bác sĩ|dược sĩ|y tá|điều dưỡng)", r"áo blouse"),
         require=r"(?:khuyên|chỉ định|kê|tin dùng|đang dùng|sử dụng|phân phối|bán|dùng)"),
    Rule("R07", CAN_CAN_CU, "THANH_PHAN_AN_TOAN", "Luật QC Điều 19 khoản 1; Luật TMĐT Điều 24 khoản 4",
         (r"không (?:gây )?kích ứng", r"an toàn tuyệt đối", r"an toàn (?:cho )?(?:mọi|tất cả|cả)",
          r"(?:ai|da nào|mọi người|người nào) (?:dùng|xài|sử dụng) cũng (?:được|ok)", r"mọi (?:loại|làn) da",
          r"tất cả (?:các )?(?:loại|làn) da", r"(?:bà|mẹ) bầu", r"cho con bú",
          r"(?:trẻ em|em bé|trẻ sơ sinh) (?:dùng|xài|sử dụng) (?:được|thoải mái)", r"không (?:gây )?(?:hại|độc)",
          # guideline v15: naming an absent substance ("không chì, không corticoid") is an ingredient claim, not R07,
          # even after "đảm bảo"; only "hoàn toàn không…" is
          # guideline v3, v6, v10 ("không hề")
          r"(?:hoàn toàn không|không bao giờ|không hề) (?:bị |gây )?(?:kích ứng|mỏng đỏ|châm chích|bào mòn|rát|hại|độc|khô căng|khó chịu)",
          # guideline v15: "không … một chút nào"; any body area, unless an exception follows (left to the labels)
          r"không (?:bị |gây )?(?:kích ứng|châm chích|rát|khô căng|mỏng đỏ|khó chịu)(?:\s+\w+){0,2}\s+(?:một )?(?:chút|tí) nào",
          r"vùng(?: da)? nào (?:cũng|dùng|xài)(?: cũng)? (?:được|ok)"),
         require=r"(?:dùng|xài|sử dụng|an toàn|được|vô tư|thoải mái|kích ứng|lành tính|hại|độc|hoàn toàn không|không bao giờ|không hề|chút nào|tí nào)",
         exclude=r"hầu hết",  # guideline v15: "hầu hết tất cả làn da" is not absolute
         negatable=False),
    Rule("R08", CAN_CAN_CU, "GIA",
         "Luật QC Điều 8 khoản 9, 11; Luật TMĐT Điều 24 khoản 4; NĐ 81/2018 (hợp nhất 55/VBHN-BCT) Điều 10",
         (r"giá gốc", r"giá niêm yết", r"giá thị trường", r"giá (?:ngoài|bên ngoài|ở ngoài) ", r"rẻ nhất", r"rẻ hơn",
          r"giá (?:chưa|chưa bao giờ|không bao giờ) (?:từng )?có",  # guideline v8: same meaning as "rẻ nhất"
          rf"từ {NUM}(?:\s*(?:k|nghìn|ngàn))?\s+(?:còn|xuống)\s+{NUM}", rf"(?:giảm|sale|off)(?: giá)?(?: tới| đến| lên tới)? {PERCENT}"),
         negatable=False),
    Rule("R09", CAN_CAN_CU, "KHUYEN_MAI", "Luật TMĐT Điều 24 khoản 4; NĐ 81/2018 (hợp nhất) Điều 16",
         (r"chỉ (?:có |áp dụng )?(?:trong|ở|tại) (?:phiên )?live", r"chỉ (?:có |áp dụng )?(?:trong |cho )?(?:ngày )?(?:hôm nay|tối nay)",
          rf"(?:chỉ còn|còn đúng|còn có|chỉ có) {NUM} (?:suất|hộp|chai|đơn|sản phẩm|set|combo|bộ|tuýp|lọ|slot)",
          r"số lượng có hạn", r"(?:hết|qua|tắt|sau) (?:live|phiên|giờ)(?: này)? (?:là|thì|sẽ) (?:về|lên|tăng|trả)",
          r"(?:xuống|hết|tắt|qua) (?:live|phiên)(?: này)? (?:là|thì) (?:hết|không còn|mất)",  # v5
          rf"{NUM} phút (?:cuối|nữa thôi)", r"flash sale", r"khung giờ vàng", r"giờ vàng",
          # guideline v7: a countdown to the end of the code; a gift only for orders placed in the live
          rf"{NUM} (?:giây|phút) nữa(?: \w+){{0,2}} hết (?:mã|quỹ|voucher|deal|ưu đãi|giá|quà|suất)",
          r"ngoài live (?:là |thì )?(?:không|hông|hổng) (?:có|còn)",
          # guideline v15: "không còn deal như trên live này" contrasts the live with afterwards
          r"(?:không|hông|hổng) (?:còn|có)(?:\s+\w+){0,5}\s+như (?:trên|trong) live"),
         negatable=False),
    Rule("R10", CAN_CAN_CU, "BAO_HANH_DOI_TRA", "Luật TMĐT Điều 24 khoản 4; Luật QC Điều 8 khoản 9",
         (r"hoàn tiền", r"đổi trả", r"(?:một|1) đổi (?:một|1)", r"bảo hành", r"cam kết",
          r"không (?:hiệu quả|hợp|ưng|thích)(?: thì)? (?:hoàn|trả|đổi)", r"bao (?:test|check|đổi|trả|hoàn)", r"đền (?:tiền|gấp)"),
         negatable=False),
    Rule("R11", VI_PHAM, "*",
         "Luật QC Điều 15a khoản 3 điểm a; NĐ 87/2026 Điều 51 khoản 3; định nghĩa ở NĐ 55/2024 Điều 2 khoản 1",
         ((r"(?:chị|em|mình|tôi|anh|tui|tớ)\s+(?:cũng\s+)?(?:chưa|không)\s+(?:có\s+)?(?:dùng|xài|sử dụng|thử)\s+"
           r"(?:qua\s+|thử\s+)?(?:sản phẩm|con|em|cái|loại|bé|món)\s+(?:này|đó|nè)"),
          r"chưa (?:dùng|xài) (?:thử |qua )?(?:nhưng|mà) (?:nghe|thấy|người ta|mọi người)",
          r"nghe (?:nói|người ta nói|mọi người nói) (?:là )?(?:tốt|hay|đỉnh|xịn|ok|hiệu quả)"),
         negatable=False),
    Rule("R12", CAN_CAN_CU, "CONG_DUNG",
         "NĐ 342/2025 Điều 4 khoản 2 (phù hợp tính năng, công dụng đã công bố); thêm theo guideline v1",
         (r"(?:làm )?mờ (?:vết )?(?:thâm|nám|tàn nhang|sẹo|nếp nhăn)", r"dưỡng trắng", r"làm trắng", r"trắng da",
          r"trắng sáng", r"bật tông", r"nâng tông", r"giảm (?:mụn|thâm|nám|dầu|bã nhờn|lỗ chân lông)",
          # preventing acne or melasma is R12, not R01 (guideline v4)
          r"ngừa (?:mụn|thâm|nám)", r"hạn chế\s+(?:\w+\s+){0,2}(?:mụn|thâm|nám)", r"kiềm dầu", r"se khít",
          r"thu nhỏ lỗ chân lông",
          # aging claims are R02 since guideline v3; appearance stays here
          r"trông (?:trẻ|săn chắc)", r"căng bóng", r"phục hồi (?:da|hàng rào)", r"tái tạo da",
          r"sáng da", r"đều màu da",
          # guideline v7: pigment and bacteria are not in Phụ lục 03-MP, so these stay R12 (not R01)
          r"(?:ức chế|phân hủy|phân huỷ|giảm) (?:hắc tố|melanin|sắc tố)", r"kháng khuẩn")),
)
LEVEL_ORDER = {VI_PHAM: 2, CAN_CAN_CU: 1}


def normalize(text: str) -> str:
    """NFC (decomposed accents happen in ASR output and in pasted text), lower case, single spaces."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).lower()).strip()


_COMPILED = [(rule, [re.compile(rf"(?<!\w){c}(?!\w)") for c in rule.cues],
              re.compile(rule.require) if rule.require else None, re.compile(rule.exclude) if rule.exclude else None)
             for rule in RULES]


def match(text: str) -> list[Hit]:
    """Every rule cue found in one utterance, in text order (offsets refer to the normalized text)."""
    t = normalize(text)
    hits = []
    for rule, cues, require, exclude in _COMPILED:
        if require and not require.search(t):
            continue
        for cue in cues:
            for m in cue.finditer(t):
                if rule.negatable and NEGATION.search(t[max(0, m.start() - 25):m.start()]):
                    continue
                if exclude and exclude.search(t[max(0, m.start() - EXCLUDE_WINDOW):m.end() + EXCLUDE_WINDOW]):
                    continue
                hits.append(Hit(rule.id, rule.level, rule.aspect, m.group(0), m.start(), m.end()))
    return sorted(hits, key=lambda h: (h.start, h.rule))


def top_level(hits: list[Hit]) -> str | None:
    """The most severe default level among the hits (None: no rule matched)."""
    return max((h.level for h in hits), key=LEVEL_ORDER.get, default=None)
