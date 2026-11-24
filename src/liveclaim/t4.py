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
INSTRUCTIONS = (
    "Bạn hỗ trợ người kiểm duyệt livestream bán mỹ phẩm chăm sóc da tại Việt Nam. Mức rủi ro và căn cứ của mỗi phát ngôn "
    "đã được xác định trước. Hãy viết một câu tiếng Việt, tối đa 30 từ, nói rõ từ ngữ nào trong lời nói khiến nó rơi vào "
    "mức đó, theo cách giải thích của các tiền lệ đã duyệt. Bám vào từ ngữ cụ thể của phát ngôn; chỉ nói \"gây hiểu nhầm "
    "là thuốc\" khi tiền lệ nói vậy. Không nêu mã quy tắc hay số điều khoản, không đổi mức rủi ro, không dùng từ \"vi phạm\" "
    "mà dùng \"có dấu hiệu\", \"cần căn cứ\". Trả lời bằng JSON đúng schema."
)
LEVEL_NAME = {"VI_PHAM": "có dấu hiệu vi phạm", "CAN_CAN_CU": "cần có căn cứ chứng minh", "KHONG_RUI_RO": "không có rủi ro"}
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


def user_prompt(claim: str, aspect: str, product: str | None, risk: str, cited: list[str], near: list[Precedent]) -> str:
    """The claim, its level and basis, and how reviewed claims of that level were explained."""
    basis = "\n".join(cited) or "(chưa có căn cứ cụ thể)"
    examples = [p for p in near if p.why and p.risk == risk][:EXAMPLES]
    shown = "\n".join(f'- "{p.text}": {p.why}' for p in examples) or "(không có)"
    return (f"TIỀN LỆ CÙNG MỨC\n{shown}\n\nPHÁT NGÔN\nSản phẩm: {product or 'chưa rõ'}\nKhía cạnh: {aspect}\n\"{claim}\"\n\n"
            f"MỨC RỦI RO: {LEVEL_NAME[risk]}\n\nCĂN CỨ\n{basis}")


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
