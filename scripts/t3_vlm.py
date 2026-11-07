"""Can a VLM name the product where the T3 tracker is unsure? Measured on a sample before it goes in the pipeline.

    docker compose -f infra/docker-compose.yml --profile llm up -d llm
    uv run python scripts/t3_vlm.py [--n 60]

The tracker (pin + HMM, online) is unsure on about 14% of utterances (top belief below 0.6), nearly all without a
pinned card, and wrong on 80% of them (docs/03-ai.md T3). For a sample of those, Qwen3-VL gets the keyframe at
the end of the utterance at full size (the package text is what tells products apart), what the seller said in the
last three utterances, and the catalog, and answers a code or NONE. A gold product outside the catalog (X) counts
as right when the answer is NONE. Answers are cached in data/derived/t3_vlm.jsonl, so a rerun only adds new ones.
"""

import argparse
import base64
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).parent))
from t3_eval import load

from liveclaim.t3 import NONE, Params, emissions, forward_step, transition
from liveclaim.vision import product_text

ARCHIVE = Path("/mnt/d/liveclaim/sessions")
CACHE = Path("data/derived/t3_vlm.jsonl")
LLM = "http://localhost:28090/v1/chat/completions"
UNSURE = 0.6
SYSTEM = ("Bạn xem một khung hình livestream bán mỹ phẩm và lời người bán vừa nói. Hãy chọn sản phẩm mà người bán "
          "đang giới thiệu, trong danh mục cho sẵn. Dựa vào chữ trên bao bì sản phẩm người bán đang cầm hoặc chỉ vào, "
          "và vào lời nói. Nếu sản phẩm đang giới thiệu không có trong danh mục, hoặc không xác định được, trả lời NONE.")


def unsure_utterances() -> list[dict]:
    """Every utterance on which the online tracker's top belief is below UNSURE, with what the VLM needs."""
    out = []
    params = Params()
    for w in load():
        if not (ARCHIVE / w["session_id"] / "keyframes.jsonl").exists():
            continue
        frames = [json.loads(line) for line in (ARCHIVE / w["session_id"] / "keyframes.jsonl").open(encoding="utf-8")]
        times = np.array([f["session_ms"] for f in frames])
        states = [*w["codes"], NONE]
        index = {c: i for i, c in enumerate(w["codes"])}
        trans = transition(len(states), params.stay)
        belief = np.full(len(states), 1 / len(states))
        for u, (score, pin, gold) in enumerate(zip(w["scores"], w["pins"], w["gold"], strict=True)):
            belief = forward_step(belief, emissions(score, index.get(pin), params), trans)
            if gold == "OUT_OF_DOMAIN" or belief.max() >= UNSURE or gold == NONE:
                continue
            at = int(np.searchsorted(times, w["start_ms"] + w["ends"][u] * 1000, side="right")) - 1
            out.append({"key": f"{w['session_id']}:{w['start_ms']}:{u}", "fold": w["fold"], "gold": gold,
                        "in_catalog": gold in w["codes"], "tracker": states[int(belief.argmax())],
                        "confidence": round(float(belief.max()), 3), "pin": pin,
                        "frame": str(ARCHIVE / w["session_id"] / frames[max(at, 0)]["file"]),
                        "speech": w["texts"][max(0, u - 2):u + 1],
                        "catalog": [(c, product_text(n)[:90]) for c, n in zip(w["codes"], w["names"], strict=True)]})
    return out


def ask(item: dict) -> tuple[str, float]:
    image = base64.b64encode(Path(item["frame"]).read_bytes()).decode()
    catalog = "\n".join(f"{c}: {n}" for c, n in item["catalog"])
    speech = " / ".join(item["speech"])
    codes = [c for c, _ in item["catalog"]] + ["NONE"]
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
        {"type": "text", "text": f"Lời người bán: \"{speech}\"\n\nDanh mục:\n{catalog}\n\nSản phẩm đang được giới "
                                 "thiệu là mã nào?"}]}],
            "temperature": 0, "max_tokens": 20,
            "response_format": {"type": "json_schema", "json_schema": {"name": "product", "schema": {
                "type": "object", "required": ["product"], "additionalProperties": False,
                "properties": {"product": {"type": "string", "enum": codes}}}}}}
    started = time.time()
    res = requests.post(LLM, json=body, timeout=600)
    res.raise_for_status()
    return json.loads(res.json()["choices"][0]["message"]["content"])["product"], time.time() - started


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()
    pool = unsure_utterances()
    catalog = [x for x in pool if x["in_catalog"]]
    outside = [x for x in pool if not x["in_catalog"]]
    print(f"{len(pool)} unsure utterances: {len(catalog)} with a catalog product, {len(outside)} outside the catalog")
    rng = random.Random(363)
    n_out = round(args.n * len(outside) / len(pool))
    sample = rng.sample(catalog, args.n - n_out) + rng.sample(outside, n_out)
    done = {}
    if CACHE.exists():
        done = {r["key"]: r for r in map(json.loads, CACHE.open(encoding="utf-8"))}
    with CACHE.open("a", encoding="utf-8") as f:
        for i, item in enumerate(sample):
            if item["key"] in done:
                continue
            answer, seconds = ask(item)
            row = {k: item[k] for k in ("key", "fold", "gold", "in_catalog", "tracker", "confidence", "pin")}
            done[item["key"]] = {**row, "vlm": answer, "seconds": round(seconds, 1)}
            f.write(json.dumps(done[item["key"]], ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i + 1}/{len(sample)} gold {item['gold']} tracker {item['tracker']} vlm {answer} {seconds:.0f} s",
                  flush=True)
    rows = [done[x["key"]] for x in sample]

    def right(r: dict, answer: str) -> bool:
        return answer == r["gold"] if r["in_catalog"] else answer == NONE

    for name, part in (("catalog product", [r for r in rows if r["in_catalog"]]),
                       ("outside the catalog", [r for r in rows if not r["in_catalog"]]), ("all", rows)):
        if part:
            print(f"{name:20} n={len(part):3}  tracker {np.mean([right(r, r['tracker']) for r in part]):.3f}  "
                  f"VLM {np.mean([right(r, r['vlm']) for r in part]):.3f}  "
                  f"VLM says NONE {np.mean([r['vlm'] == NONE for r in part]):.3f}")
    print(f"seconds per call: median {np.median([r['seconds'] for r in rows]):.0f}, "
          f"max {max(r['seconds'] for r in rows):.0f}")


if __name__ == "__main__":
    main()
