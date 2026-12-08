"""T4: legal assessment of a flagged claim (docs/03-ai.md).

Level, rule and citation come from two cheap sources, and the LLM only explains them. Measured on the held-out
channels (07/11/2026): Qwen3-VL-4B deciding by itself with precedents reached macro-F1 0.63, flagged 14 of 20
CAN_CAN_CU claims as violations, and its citations fit a reviewed rule 65% of the time. T2 reaches 0.80, a vote of
seven precedents 0.81, and the higher of the two 0.815 with VI_PHAM precision and recall both 0.81; articles from
the precedents' rules fit 88% of the time. When T2 and the vote agree they are right 90% of the time, so their
agreement goes to the moderator as a confidence signal. On the reviewed dev channels (24/11/2026) T2's VI_PHAM
precision fell to 0.50 and the higher of the two to 0.674 against the vote's 0.728, so a violation now needs the
vote (`combine`): 0.725 on dev, 0.795 on val.

Matching spoken claims against spoken claims works where matching them against law text does not (docs/03-ai.md).
The articles' verbatim text sits in a fixed prompt prefix, which llama.cpp keeps in its cache. All law text comes
from `legal/text/` through `liveclaim.legal`; nothing here restates a provision. The output is a flag for a person.
"""

from __future__ import annotations

import collections
import json
import re
import unicodedata
from dataclasses import dataclass

from liveclaim.legal import RULE_CHUNKS, Chunk

RISKS = ["VI_PHAM", "CAN_CAN_CU", "KHONG_RUI_RO"]
# Chunks of the fixed prefix: the rule table's articles, the skincare part of the appendix.
PREFIX_IDS = [
    "nd-342-2025-ndcp:D4:K2", "nd-342-2025-ndcp:D4:K4", "nd-87-2026-ndcp:D70:K3:c", "nd-87-2026-ndcp:D70:K4:b",
    "tt-06-2011-byt:PL03:4", "tt-06-2011-byt:PL03:5", "vbhn-88-2025-vpqh:D19:K1", "vbhn-88-2025-vpqh:D8:K9",
    "vbhn-88-2025-vpqh:D8:K11", "nd-87-2026-ndcp:D50:K2:a", "luat-122-2025-qh15:D24:K4",
    "vbhn-88-2025-vpqh:D15a:K3:a", "nd-87-2026-ndcp:D51:K3", "vbhn-55-2026-bct:D10:K1",
]
# Prompt v2 (07/12/2026): with v1, reviewed ratings on test (docs/05-danh-gia.md §1c) found the drafts calling claims
# "misleading as a drug" where that did not fit (36 of 98) and writing "vi phạm", mostly "không vi phạm" (21); CAN_CAN_CU
# reasons were the weakest. v2 says what each level's reason should point at, names the rule table's sign for the
# level's rules, and keeps rule codes out of the examples. Chosen against v1 on dev (scripts/t4_eval.py --prompt).
INSTRUCTIONS = (
    "Bạn hỗ trợ người kiểm duyệt livestream bán mỹ phẩm chăm sóc da tại Việt Nam. Mức rủi ro và căn cứ của mỗi phát ngôn "
    "đã được xác định trước. Hãy viết một câu tiếng Việt, tối đa 30 từ, chỉ ra từ ngữ cụ thể trong lời nói khiến nó rơi vào "
    "mức đó, theo hướng dẫn của mức và cách giải thích của các tiền lệ đã duyệt. Không nêu mã quy tắc hay số điều khoản, "
    "không đổi mức rủi ro. Không dùng chữ \"vi phạm\" dưới bất kỳ dạng nào, kể cả \"không vi phạm\"; dùng \"có dấu hiệu\", "
    "\"cần căn cứ\", \"không có rủi ro\". Trả lời bằng JSON đúng schema."
)
LEVEL_NAME = {"VI_PHAM": "có dấu hiệu vi phạm", "CAN_CAN_CU": "cần có căn cứ chứng minh", "KHONG_RUI_RO": "không có rủi ro"}
LEVEL_GUIDE = {
    "VI_PHAM": "Nêu từ ngữ cho thấy dấu hiệu bên dưới. Chỉ nói \"gây hiểu nhầm là thuốc\" khi lời nói gán công dụng "
               "chữa, trị, loại bỏ một bệnh hay tình trạng da.",
    "CAN_CAN_CU": "Nêu từ ngữ khẳng định mà người bán phải có tài liệu chứng minh, và cần chứng minh điều gì. Không nói "
                  "\"thuốc\" hay \"gây hiểu nhầm là thuốc\".",
    "KHONG_RUI_RO": "Nêu vì sao lời nói chỉ là mô tả, cảm nhận hay thông tin thông thường, không cần chứng minh thêm.",
}
# The sign of each rule, from the rule table (docs/02-du-lieu.md §5.4), without its code; for CAN_CAN_CU, what is to be
# shown. Only rules whose level is the assessed one are given, so a downgraded violation is not argued as a drug claim.
SIGNS = {
    "R01": "gán công dụng điều trị, chữa hay loại bỏ một bệnh, tình trạng da",
    "R02": "hứa thay đổi cấu trúc da vĩnh viễn, hay chống, làm giảm, đảo ngược lão hóa",
    "R03": "nêu hiệu quả bằng con số, mốc thời gian, hiệu quả tức thì hay \"hoàn toàn\"; cần số liệu chứng minh",
    "R04": "tuyệt đối hóa (nhất, số 1, duy nhất) hay so với sản phẩm khác; cần tài liệu hợp pháp chứng minh",
    "R05": "khẳng định xuất xứ, hàng chính hãng; cần giấy tờ nguồn gốc",
    "R06a": "nêu chứng nhận, kiểm nghiệm; cần giấy chứng nhận hay phiếu kiểm nghiệm",
    "R06b": "dùng danh nghĩa, hình ảnh, trang phục của bác sĩ, nhân viên hay cơ sở y tế",
    "R07": "khẳng định an toàn tuyệt đối, cho mọi làn da hay cho bà bầu, trẻ nhỏ; cần kết quả thử nghiệm",
    "R08": "so giá với một giá tham chiếu cụ thể hay nói rẻ nhất; cần giá tham chiếu có thật",
    "R09": "giới hạn thời gian, số lượng của ưu đãi; ưu đãi phải đúng như lời nói",
    "R10": "cam kết hoàn tiền, bảo hành hay cam kết hiệu quả; cần chính sách thực hiện được",
    "R11": "người giới thiệu tự nhận chưa dùng hay chưa hiểu rõ sản phẩm",
    "R12": "công dụng cụ thể vượt chức năng cơ bản của loại sản phẩm; cần khớp công dụng đã công bố",
}
RULE_NAME = {
    "R01": "dấu hiệu điều trị", "R02": "dấu hiệu chống lão hóa, thay đổi cấu trúc da", "R03": "hiệu quả định lượng",
    "R04": "tuyệt đối hóa, so sánh", "R05": "xuất xứ", "R06a": "chứng nhận, kiểm nghiệm", "R06b": "danh nghĩa y tế",
    "R07": "an toàn tuyệt đối", "R08": "so giá", "R09": "giới hạn ưu đãi", "R10": "cam kết hoàn tiền, hiệu quả",
    "R11": "chưa dùng sản phẩm", "R12": "công dụng vượt chức năng cơ bản",
}
SIGN_LEVEL = {"R01": "VI_PHAM", "R02": "VI_PHAM", "R06b": "VI_PHAM", "R11": "VI_PHAM"}  # the others: CAN_CAN_CU
ORDER = {r: i for i, r in enumerate(reversed(RISKS))}
EXAMPLES = 2


@dataclass(frozen=True)
class Precedent:
    text: str
    risk: str
    rules: tuple[str, ...]
    score: float = 0.0
    source: str = "label"
    why: str = ""  # the reviewed reason, written for this claim


def law_block(chunks: dict[str, Chunk]) -> str:
    return "\n".join(f"[{cid}] {chunks[cid].citation}: {chunks[cid].text}" for cid in PREFIX_IDS)


def system_prompt(chunks: dict[str, Chunk]) -> str:
    return f"{INSTRUCTIONS}\n\nCĂN CỨ\n{law_block(chunks)}"


def plain_reason(why: str) -> str:
    """A reviewed reason without the annotators' shorthand: rule codes become short names; guideline versions and
    later notes go."""
    why = why.split("| Chốt sau:")[0]
    why = re.sub(r"\s*\(\s*(?:theo\s+)?(?:v\d+|HD[\d.]+[^)]*)\s*\)", "", why)
    why = re.sub(r"\s*(?:theo\s+)?\b(?:HD[\d.]+(?:\s+v\d+)?|guideline\s+v\d+|v\d+)\b", "", why)
    why = re.sub(r"\b(R\d{2}[ab]?)\b", lambda m: RULE_NAME.get(m.group(1), m.group(1)), why)
    why = why.replace("dấu hiệu dấu hiệu", "dấu hiệu")
    return re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", why)).strip(" :;,")


def signs_of(risk: str, rules: list[str] | tuple[str, ...]) -> list[str]:
    return [SIGNS[r] for r in rules if r in SIGNS and SIGN_LEVEL.get(r, "CAN_CAN_CU") == risk][:2]


def user_prompt(claim: str, aspect: str, product: str | None, risk: str, cited: list[str], near: list[Precedent],
                rules: list[str] | tuple[str, ...] = ()) -> str:
    """The claim, its level, what a reason at that level points at, its basis, and how reviewed claims of that level
    were explained."""
    basis = "\n".join(cited) or "(chưa có căn cứ cụ thể)"
    examples = [p for p in near if p.why and p.risk == risk][:EXAMPLES]
    shown = "\n".join(f'- "{p.text}": {plain_reason(p.why)}' for p in examples) or "(không có)"
    signs = "\n".join(f"- {s}" for s in signs_of(risk, rules)) or "(không có)"
    return (f"TIỀN LỆ CÙNG MỨC\n{shown}\n\nPHÁT NGÔN\nSản phẩm: {product or 'chưa rõ'}\nKhía cạnh: {aspect}\n\"{claim}\"\n\n"
            f"MỨC RỦI RO: {LEVEL_NAME[risk]}\nHƯỚNG DẪN: {LEVEL_GUIDE[risk]}\nDẤU HIỆU THEO BẢNG QUY TẮC\n{signs}\n\n"
            f"CĂN CỨ\n{basis}")


def schema() -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["reason"],
            "properties": {"reason": {"type": "string", "maxLength": 240}}}


def request_body(system: str, user: str) -> dict:
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": 0,
            "max_tokens": 120, "cache_prompt": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "explanation", "schema": schema()}}}


def parse_reply(content: str) -> str:
    """The explanation; a truncated reply fails here and the caller falls back to a template."""
    reason = json.loads(content)["reason"].strip()
    if not reason:
        raise ValueError("empty reason")
    return reason


def _words(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", text).lower()).split())


COPIES = [_words(t) for t in (*LEVEL_GUIDE.values(), *SIGNS.values())]


def check_reason(reason: str, claim: str, risk: str) -> str:
    """The LLM's sentence without a stated verdict; ValueError, so the caller keeps the template, when it says nothing
    of its own. Against the instruction the 4B model still writes "(không) vi phạm" in a quarter of its drafts (dev,
    08/12/2026); the verdict is the moderator's, so the clause stating it is cut at the comma before it. Only
    VI_PHAM keeps its level's own name, "có dấu hiệu vi phạm"."""
    verdict = re.compile(r"(?<!có dấu hiệu )vi phạm" if risk == "VI_PHAM" else r"vi phạm", re.IGNORECASE)
    found = verdict.search(reason)
    if found:
        cut = max(reason.rfind(",", 0, found.start()), reason.rfind(";", 0, found.start()))
        if cut <= 0:
            raise ValueError("the reason is a verdict")
        reason = reason[:cut].rstrip() + "."
    words = _words(reason)
    if len(words.split()) < 4 or words in _words(claim) or any(words in c for c in COPIES):
        raise ValueError("the reason only repeats the claim or the guide")
    return reason


def template_reason(risk: str, near: list[Precedent]) -> str:
    """The explanation when no LLM answers."""
    example = f' Tiền lệ gần nhất: "{near[0].text}".' if near else ""
    return f"Phát ngôn {LEVEL_NAME[risk]} theo mô hình và các tiền lệ đã duyệt.{example}"


def combine(t2_risk: str | None, voted: str | None) -> str:
    """The higher of the two levels, except that a violation needs the precedents' vote when there is one.

    On the reviewed dev channels (24/11/2026) T2's VI_PHAM calls that the vote did not share were right 1 time in 8,
    those both made 6 in 6. Q3 still raises its HIGH alert from T2 alone, so no alert is lost: such an alert is
    assessed CAN_CAN_CU, and the dashboard shows the two disagree and asks for a close look.
    """
    known = [r for r in (t2_risk, voted) if r]
    if not known:
        return "CAN_CAN_CU"
    risk = max(known, key=ORDER.get)
    return "CAN_CAN_CU" if risk == "VI_PHAM" and voted not in (None, "VI_PHAM") else risk


def vote(precedents: list[Precedent], k: int = 7) -> tuple[str | None, list[str]]:
    """Majority risk of the nearest precedents and their rules by frequency: a baseline, and a cheap verdict."""
    near = precedents[:k]
    if not near:
        return None, []
    risk = collections.Counter(p.risk for p in near).most_common(1)[0][0]
    rules = collections.Counter(r for p in near if p.risk == risk for r in p.rules)
    return risk, [r for r, _ in rules.most_common()]


def articles_of(rules: list[str]) -> list[str]:
    """Chunk ids behind rules, in rule order, without repeats."""
    out: list[str] = []
    for rule in rules:
        out += [c for c in RULE_CHUNKS.get(rule, []) if c not in out]
    return out
