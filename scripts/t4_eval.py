"""Evaluate T4 on the held-out channels (docs/05-danh-gia.md): level and citations, then sample explanations.

    uv run python scripts/t4_eval.py --no-llm
    uv run python scripts/t4_eval.py --no-llm --dev       # reviewed dev spans against every train precedent
                                                          # (run scripts/t2_eval.py --set dev first)
    uv run python scripts/t4_eval.py --no-llm --test      # reviewed test spans, same precedents
                                                          # (run scripts/t2_eval.py --set test first)
    uv run python scripts/t4_eval.py --url http://localhost:28090 --per-class 4     # explanations for hand rating
    uv run python scripts/t4_eval.py --test --per-class 34 --out data/t4/explanations_test.jsonl   # resumable

Precedents are the reviewed claims of the train channels. Claims come from the seven held-out channels, on gold
spans, so the level is judged apart from span extraction. A citation counts when the claim has reviewed rules and
at least one cited article belongs to them. The LLM only writes explanations: on its own it reached macro-F1 0.63
against 0.80 for T2 (run of 07/11/2026; see liveclaim/t4.py).
"""

import argparse
import collections
import json
import random
import time
import urllib.request
from pathlib import Path

import numpy as np

from liveclaim.dataset.claims import SPLIT, load_eval, load_windows, val_channels
from liveclaim.embed import Embedder
from liveclaim.legal import RULE_CHUNKS, load_chunks
from liveclaim.t4 import (
    EXAMPLES,
    LEVEL_NAME,
    ORDER,
    RISKS,
    Precedent,
    articles_of,
    check_reason,
    combine,
    law_block,
    parse_reply,
    request_body,
    system_prompt,
    template_reason,
    user_prompt,
    vote,
)
from liveclaim.text import words_of

NEIGHBOURS = 7
# The drafting prompt before 07/12/2026, verbatim, so v2 (liveclaim.t4) can be compared with it on the same claims.
INSTRUCTIONS_V1 = (
    "Bạn hỗ trợ người kiểm duyệt livestream bán mỹ phẩm chăm sóc da tại Việt Nam. Mức rủi ro và căn cứ của mỗi phát ngôn "
    "đã được xác định trước. Hãy viết một câu tiếng Việt, tối đa 30 từ, nói rõ từ ngữ nào trong lời nói khiến nó rơi vào "
    "mức đó, theo cách giải thích của các tiền lệ đã duyệt. Bám vào từ ngữ cụ thể của phát ngôn; chỉ nói \"gây hiểu nhầm "
    "là thuốc\" khi tiền lệ nói vậy. Không nêu mã quy tắc hay số điều khoản, không đổi mức rủi ro, không dùng từ \"vi phạm\" "
    "mà dùng \"có dấu hiệu\", \"cần căn cứ\". Trả lời bằng JSON đúng schema."
)


def user_prompt_v1(claim: str, aspect: str, product: str | None, risk: str, cited: list[str], near: list[Precedent]) -> str:
    basis = "\n".join(cited) or "(chưa có căn cứ cụ thể)"
    examples = [p for p in near if p.why and p.risk == risk][:EXAMPLES]
    shown = "\n".join(f'- "{p.text}": {p.why}' for p in examples) or "(không có)"
    return (f"TIỀN LỆ CÙNG MỨC\n{shown}\n\nPHÁT NGÔN\nSản phẩm: {product or 'chưa rõ'}\nKhía cạnh: {aspect}\n\"{claim}\"\n\n"
            f"MỨC RỦI RO: {LEVEL_NAME[risk]}\n\nCĂN CỨ\n{basis}")



def load_claims(fold: str | None = None) -> tuple[list[dict], list[dict]]:
    """(claims to judge, precedents): val channels against the other train channels, or dev or test against all of
    train (the precedents scripts/index_precedents.py loads into Qdrant). Test takes reviewed batches only."""
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    pairs = load_windows()
    held_out = set() if fold else val_channels(split, {w["session_id"].split("_")[0] for w, _ in pairs})
    pairs = [(w, labels, w["session_id"].split("_")[0] in held_out) for w, labels in pairs]
    if fold:
        judged, unreviewed = load_eval(fold)
        if unreviewed:
            print(f"{fold}: {', '.join(unreviewed)} not reviewed" + (", left out" if fold == "test" else ""))
        pairs += [(w, labels, True) for w, labels in judged]
    held, past = [], []
    for _window, labels, judged in pairs:
        target = held if judged else past
        target += [{"text": s["text"], "aspect": s["aspect"], "risk": s["risk"], "rules": tuple(s.get("rules", [])),
                    "product": s.get("product"), "why": s.get("why", "")} for s in labels["spans"]]
    unique = {c["text"]: c for c in past}
    return held, sorted(unique.values(), key=lambda c: c["text"])


def report(name: str, pairs: list[tuple[str, str]]) -> None:
    f1s = []
    detail = []
    for r in RISKS:
        tp = sum(g == r and p == r for g, p in pairs)
        predicted = sum(p == r for _, p in pairs)
        actual = sum(g == r for g, _ in pairs)
        precision = tp / predicted if predicted else 0
        recall = tp / actual if actual else 0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0)
        detail.append(f"{r[:6]} P {precision:.2f} R {recall:.2f}")
    print(f"{name:34} macro-F1 {sum(f1s) / 3:.3f}  " + "  ".join(detail) + f"  n={len(pairs)}", flush=True)


def t2_on_gold(path: Path = Path("data/t2/t2/val_predictions.jsonl")) -> dict[str, str]:
    """T2's level on gold spans of the judged claims, from saved predictions."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for gold, risk in zip(row["gold"], row["gold_risk_pred"], strict=True):
            out[" ".join(row["words"][gold[0]:gold[1]])] = risk
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--url", default="http://localhost:28090")
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("data/t4/explanations.jsonl"))
    ap.add_argument("--prompt", choices=("v1", "v2"), default="v2", help="v1: the prompt before 07/12, for comparison")
    args = ap.parse_args()
    fold = "test" if args.test else "dev" if args.dev else None
    held, past = load_claims(fold)
    if not held:
        raise SystemExit(f"no {fold or 'held-out'} claim to judge")
    embedder = Embedder("models/embed/multilingual-e5-small", threads=4)
    index = np.stack([embedder.passage(c["text"]) for c in past])

    def neighbours(text: str) -> list[Precedent]:
        scores = index @ embedder.query(text)
        return [Precedent(past[i]["text"], past[i]["risk"], past[i]["rules"], float(scores[i]), "label", past[i]["why"])
                for i in np.argsort(-scores)[:NEIGHBOURS]]

    print(len(held), f"{fold} claims," if fold else "held-out claims,", len(past), "precedents")
    t2 = t2_on_gold(Path(f"data/derived/t2_eval_{fold}_predictions.jsonl")) if fold else t2_on_gold()
    known = [c for c in held if " ".join(words_of(c["text"])) in t2]
    report("T2", [(c["risk"], t2[" ".join(words_of(c["text"]))]) for c in known])
    report("Precedent vote (7, e5-small)", [(c["risk"], vote(neighbours(c["text"]))[0]) for c in held])
    both = [(c, t2[" ".join(words_of(c["text"]))], neighbours(c["text"])) for c in known]
    report("Higher of T2 and the vote", [(c["risk"], max((r for r in (level, vote(near)[0]) if r), key=ORDER.get,
                                                           default="CAN_CAN_CU")) for c, level, near in both])
    report("Deployed: higher, VI_PHAM needs the vote", [(c["risk"], combine(level, vote(near)[0])) for c, level, near in both])
    agreed = [(c, level) for c, level, near in both if level == vote(near)[0]]
    print(f"T2 and the vote agree on {len(agreed)}/{len(both)}, right "
          f"{sum(c['risk'] == level for c, level in agreed) / len(agreed):.3f}")
    ruled = [(c, articles_of(vote(near)[1])[:3]) for c, _, near in both if c["rules"]]
    fit = sum(any(a == g or a.startswith(g + ":") or g.startswith(a + ":") for a in ids for r in c["rules"]
                  for g in RULE_CHUNKS.get(r, [])) for c, ids in ruled)
    print(f"citations from the precedents fit a reviewed rule: {fit}/{len(ruled)}")
    if args.no_llm:
        return
    rng = random.Random(363)
    by_risk = collections.defaultdict(list)
    for row in both:
        by_risk[row[0]["risk"]].append(row)
    sample = [row for r in RISKS for row in rng.sample(by_risk[r], min(args.per_class, len(by_risk[r])))]
    chunks = {c.id: c for c in load_chunks()}
    system = system_prompt(chunks) if args.prompt == "v2" else f"{INSTRUCTIONS_V1}\n\nCĂN CỨ\n{law_block(chunks)}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()  # resumable: claims already in the file are skipped, new ones appended
    if args.out.exists():
        done = {json.loads(line)["claim"]["text"] for line in args.out.read_text(encoding="utf-8").splitlines() if line}
    seconds = []
    with args.out.open("a", encoding="utf-8") as f:
        for c, level, near in sample:
            if c["text"] in done:
                continue
            voted, rules = vote(near)
            risk = combine(level, voted)
            cited = [f"{chunks[i].citation}: {chunks[i].text}" for i in articles_of(rules)[:3] if i in chunks]
            user = (user_prompt(c["text"], c["aspect"], c["product"], risk, cited, near, rules) if args.prompt == "v2"
                    else user_prompt_v1(c["text"], c["aspect"], c["product"], risk, cited, near))
            body = request_body(system, user)
            started = time.time()
            req = urllib.request.Request(f"{args.url}/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as res:
                reply = json.load(res)
            seconds.append(time.time() - started)
            raw = parse_reply(reply["choices"][0]["message"]["content"])
            row = {"claim": c, "risk": risk, "cited": cited, "reason": raw, "seconds": round(seconds[-1], 1)}
            if args.prompt == "v2":  # the assessor's check on the sentence; v1 is kept as it ran
                try:
                    row["reason"] = check_reason(raw, c["text"], risk)
                except ValueError:
                    row["reason"], row["source"] = template_reason(risk, near), "template"
                if row["reason"] != raw:
                    row["raw"] = raw
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    if not seconds:
        print("nothing left to explain")
        return
    print(f"{len(seconds)} explanations; seconds per call: median {sorted(seconds)[len(seconds) // 2]:.1f}, "
          f"first {seconds[0]:.1f}, max {max(seconds):.1f}")


if __name__ == "__main__":
    main()
