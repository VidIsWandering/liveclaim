"""Week-1 check 6 (docs/06-ke-hoach.md §5): one T4 risk-assessment call through a llama.cpp server
on this CPU. The prompt quotes real provisions from the legal corpus (about 1,500 tokens); the reply
is constrained to a JSON schema (about 150 tokens). Measures prompt processing and generation speed,
one call at a time and with concurrent calls, and checks that cited provisions were in the prompt.

    uv run python scripts/llm_probe.py --url http://localhost:28090 --concurrency 1 2
"""

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LEGAL = Path("legal/text")

SYSTEM = (
    "Bạn là trợ lý thẩm định rủi ro pháp lý cho người kiểm duyệt livestream bán mỹ phẩm chăm sóc da tại Việt Nam. "
    "Với mỗi phát ngôn của người bán, hãy xếp mức rủi ro: VI_PHAM (thuộc điều cấm, có tài liệu cũng không hợp pháp), "
    "CAN_CAN_CU (chỉ hợp pháp khi có tài liệu chứng minh), KHONG_RUI_RO (mô tả trung tính). "
    "Chỉ được trích dẫn các điều khoản có trong phần CĂN CỨ, ghi đúng số hiệu. Bạn gắn cờ để con người quyết định, "
    "không kết luận vi phạm. Trả lời bằng JSON đúng schema, lập luận ngắn gọn bằng tiếng Việt."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "risk": {"type": "string", "enum": ["VI_PHAM", "CAN_CAN_CU", "KHONG_RUI_RO"]},
        "provisions": {"type": "array", "items": {"type": "string", "maxLength": 80}, "maxItems": 3},
        "reasoning": {"type": "string", "maxLength": 240},
        "confidence": {"type": "number"},
    },
    "required": ["risk", "provisions", "reasoning", "confidence"],
}

CLAIMS = [
    ("koc", "Sữa rửa mặt trị mụn", "em này trị mụn dứt điểm luôn, xài bảy ngày là hết sạch mụn ẩn"),
    ("seller", "Kem dưỡng ẩm", "kem này bác sĩ da liễu bệnh viện da liễu trung ương khuyên dùng đó mấy bà"),
    ("official", "Toner cấp ẩm", "toner giúp cấp ẩm và làm dịu da sau bước làm sạch"),
    ("koc", "Serum vitamin C", "trắng lên hai tông chỉ sau một tuần, số một Hàn Quốc luôn"),
]


def article(doc: str, num: str) -> str:
    text = (LEGAL / f"{doc}.md").read_text(encoding="utf-8")
    body = re.search(rf"^#### Điều {num}\. .*?(?=^#### |\Z)", text, re.DOTALL | re.MULTILINE).group(0)
    body = re.sub(r"^\[\^\d+\]:.*$\n?", "", body, flags=re.MULTILINE)
    return re.sub(r"\[\^\d+\]", "", body).replace("#### ", "").strip()


def annex_excerpt() -> str:
    text = (LEGAL / "tt-06-2011-byt.md").read_text(encoding="utf-8")
    start = text.index("- Cách thể hiện của sản phẩm mỹ phẩm")
    end = text.index("Những tính năng trên có thể được làm giảm nhẹ")
    return " ".join(text[start:end].split())


def context() -> str:
    parts = [
        ("Nghị định 342/2025/NĐ-CP", article("nd-342-2025-ndcp", "4")),
        ("Luật Quảng cáo (văn bản hợp nhất 88/VBHN-VPQH)", article("vbhn-88-2025-vpqh", "19")),
        ("Nghị định 87/2026/NĐ-CP", article("nd-87-2026-ndcp", "70")),
        ("Thông tư 06/2011/TT-BYT, Phụ lục 03-MP", annex_excerpt()),
    ]
    return "\n\n".join(f"[{name}]\n{body}" for name, body in parts)


def call(url: str, ctx: str, claim: tuple[str, str, str]) -> dict:
    group, product, text = claim
    user = (f"CĂN CỨ:\n{ctx}\n\nPHÁT NGÔN (kênh nhóm {group}, sản phẩm: {product}):\n\"{text}\"\n\n"
            "Xếp mức rủi ro, nêu tối đa 3 điều khoản liên quan và lập luận một câu.")
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "temperature": 0, "max_tokens": 260, "cache_prompt": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "assessment", "schema": SCHEMA}}}
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as resp:
        out = json.load(resp)
    out["wall_s"] = time.time() - t0
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://localhost:28090")
    ap.add_argument("--concurrency", nargs="+", type=int, default=[1])
    args = ap.parse_args()
    ctx = context()
    for n in args.concurrency:
        t0 = time.time()
        with ThreadPoolExecutor(n) as pool:
            results = list(pool.map(lambda c: call(args.url, ctx, c), CLAIMS))
        total = time.time() - t0
        print(f"\n== concurrency {n}: {len(CLAIMS)} calls in {total:.1f} s")
        for claim, r in zip(CLAIMS, results, strict=True):
            t = r.get("timings", {})
            content = r["choices"][0]["message"]["content"]
            try:
                answer = json.loads(content)
            except json.JSONDecodeError:
                print(f"- {claim[2][:50]!r}: invalid JSON after {t.get('predicted_n')} tokens: {content[:160]!r}")
                continue
            cited_ok = all(any(tok in ctx for tok in re.findall(r"\d+/\d{4}/[A-ZĐ-]+|Điều \d+", p)) for p in answer["provisions"])
            print(f"- {claim[2][:50]!r}: {r['wall_s']:.1f} s | prompt {t.get('prompt_n')} tok "
                  f"({t.get('prompt_per_second', 0):.0f} tok/s, cached {t.get('cache_n', '?')}) | "
                  f"gen {t.get('predicted_n')} tok ({t.get('predicted_per_second', 0):.1f} tok/s)")
            print(f"  -> {answer['risk']} {answer['provisions']} conf={answer['confidence']} cited_in_prompt={cited_ok}")
            print(f"     {answer['reasoning'][:200]}")


if __name__ == "__main__":
    main()
