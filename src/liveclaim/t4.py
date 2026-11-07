"""T4: legal risk assessment of a flagged claim, with citations (docs/03-ai.md).

Only about ten articles ever apply, so their verbatim text sits in one fixed prompt prefix, which llama.cpp
keeps in its cache across calls (measured 12/10/2026: 100 s for a cold prompt, 5 s with the prefix cached). What
changes per call is the claim and its nearest reviewed precedents: matching spoken claims against spoken claims
works, where matching them against law text does not (docs/03-ai.md, T4).

The model can cite only ids in a JSON-schema enum, so it cannot invent an article. All law text comes from
`legal/text/` through `liveclaim.legal`; nothing here restates a provision. The output is a flag for a person.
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
    "Bạn là trợ lý thẩm định rủi ro pháp lý cho người kiểm duyệt livestream bán mỹ phẩm chăm sóc da tại Việt Nam. "
    "Với mỗi phát ngôn của người bán, hãy xếp mức rủi ro: VI_PHAM (mỹ phẩm bị nói như thuốc, tác dụng điều trị, "
    "thay đổi vĩnh viễn hay cấu trúc da; dùng danh nghĩa y tế; người bán tự nhận chưa dùng sản phẩm), CAN_CAN_CU "
    "(chỉ hợp pháp khi có tài liệu chứng minh: tác dụng cụ thể, con số, tuyệt đối hóa, xuất xứ, giá so sánh, giới "
    "hạn thời gian), KHONG_RUI_RO (mô tả trung tính, chức năng cơ bản của loại sản phẩm). Các tiền lệ đã được người "
    "duyệt xem; phát ngôn giống tiền lệ thì nên xếp giống tiền lệ. Chỉ trích dẫn mã điều khoản trong phần CĂN CỨ. "
    "Bạn gắn cờ để con người quyết định, không kết luận vi phạm. Trả lời bằng JSON đúng schema, lý do một câu ngắn."
)


@dataclass(frozen=True)
class Precedent:
    text: str
    risk: str
    rules: tuple[str, ...]
    score: float = 0.0
    source: str = "label"


def law_block(chunks: dict[str, Chunk]) -> str:
    return "\n".join(f"[{cid}] {chunks[cid].citation}: {chunks[cid].text}" for cid in PREFIX_IDS)


def system_prompt(chunks: dict[str, Chunk]) -> str:
    return f"{INSTRUCTIONS}\n\nCĂN CỨ\n{law_block(chunks)}"


def user_prompt(claim: str, aspect: str, product: str | None, precedents: list[Precedent]) -> str:
    lines = [f'- "{p.text}" → {p.risk}' + (f" ({', '.join(p.rules)})" if p.rules else "") for p in precedents]
    past = "\n".join(lines) or "(không có)"
    return f"TIỀN LỆ GẦN NHẤT\n{past}\n\nPHÁT NGÔN\nSản phẩm: {product or 'chưa rõ'}\nKhía cạnh: {aspect}\n\"{claim}\""


def schema() -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["risk", "articles", "reason"],
            "properties": {"risk": {"type": "string", "enum": RISKS},
                           "articles": {"type": "array", "maxItems": 3, "items": {"type": "string", "enum": PREFIX_IDS}},
                           "reason": {"type": "string", "maxLength": 240}}}


def request_body(system: str, user: str) -> dict:
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": 0,
            "max_tokens": 200, "cache_prompt": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "assessment", "schema": schema()}}}


def parse_reply(content: str) -> dict:
    """The model's JSON, re-checked: the schema binds generation, but a truncated reply can still fail."""
    reply = json.loads(content)
    if reply["risk"] not in RISKS:
        raise ValueError(reply["risk"])
    return {"risk": reply["risk"], "articles": [a for a in reply["articles"] if a in PREFIX_IDS], "reason": reply["reason"]}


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
