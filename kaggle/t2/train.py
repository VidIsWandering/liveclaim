"""Kaggle kernel: T2 baseline. Word-level tagging of claim spans over 6 aspects plus a 3-way risk head
(docs/models.md), compared across encoders, context and tag scheme, then the best run is exported to
ONNX int8 for the Spark UDF.

Gold spans are long (mean 12 words) and the first run predicted them in fragments, so same-aspect
predictions a few words apart are merged and one-word leftovers dropped before scoring. IO tags have no
begin tag, which removes the B/I confusion that splits a span; adjacent same-aspect spans then join.

Input dataset: claims.jsonl from `liveclaim.dataset.claims`. Output in /kaggle/working/t2: metrics.json,
val_predictions.jsonl, and model/ (model.int8.onnx, tokenizer.json, t2.json).

The risk head is one linear layer applied to every token, so its mean over a span equals the head on
the span's mean vector: the ONNX graph can return per-token risk logits and stay independent of spans.
"""

import glob
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ASPECTS = ["CONG_DUNG", "THANH_PHAN_AN_TOAN", "XUAT_XU_CHUNG_NHAN", "GIA", "KHUYEN_MAI", "BAO_HANH_DOI_TRA"]
RISKS = ["KHONG_RUI_RO", "CAN_CAN_CU", "VI_PHAM"]
SCHEMES = {"BIO": ["O"] + [f"{p}-{a}" for a in ASPECTS for p in "BI"], "IO": ["O"] + [f"I-{a}" for a in ASPECTS]}
MERGE_GAP = 4  # same-aspect predictions at most this many words apart are one span
MIN_WORDS = 2  # shorter predictions are dropped after merging
MAX_LEN = 256
MAX_CONTEXT_WORDS = 64
EPOCHS = int(os.environ.get("EPOCHS", "10"))
BATCH = 16
LR = 3e-5
OUT = "/kaggle/working/t2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RUNS = [  # encoder, context utterances, seed, tag scheme
    ("xlm-roberta-base", 0, 13, "BIO"), ("xlm-roberta-base", 0, 42, "BIO"),
    ("xlm-roberta-base", 2, 13, "BIO"), ("xlm-roberta-base", 2, 42, "BIO"),
    ("xlm-roberta-base", 0, 13, "IO"), ("xlm-roberta-base", 2, 13, "IO"),
    ("uitnlp/visobert", 0, 13, "BIO"), ("uitnlp/visobert", 0, 13, "IO"),
]


class T2(nn.Module):
    def __init__(self, name: str, n_tags: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.tags = nn.Linear(hidden, n_tags)
        self.risk = nn.Linear(hidden, len(RISKS))

    def forward(self, input_ids, attention_mask):
        h = self.dropout(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
        return self.tags(h), self.risk(h)


def encode(tokenizer, ex: dict, context: int, scheme: str = "BIO") -> dict:
    """Token ids, the first-subword position of each target word, and BIO labels at those positions."""
    words = ex["words"]
    ctx = [w for utt in ex["context"][len(ex["context"]) - context:] for w in utt][-MAX_CONTEXT_WORDS:] if context else []
    args = (ctx, words) if ctx else (words,)
    enc = tokenizer(*args, is_split_into_words=True, truncation="only_first" if ctx else True, max_length=MAX_LEN)
    seq = enc.sequence_ids()
    target_seq = 1 if ctx else 0
    first: dict[int, int] = {}
    for pos, (w, s) in enumerate(zip(enc.word_ids(), seq)):
        if w is not None and s == target_seq and w not in first:
            first[w] = pos
    positions = [first.get(i, -1) for i in range(len(words))]
    tags = ["O"] * len(words)
    for a, b, aspect, _ in ex["spans"]:
        for i in range(a, b):
            tags[i] = f"I-{aspect}"
        if scheme == "BIO":
            tags[a] = f"B-{aspect}"
    tag_id = {t: i for i, t in enumerate(SCHEMES[scheme])}
    labels = [-100] * len(enc["input_ids"])
    for i, pos in enumerate(positions):
        if pos >= 0:
            labels[pos] = tag_id[tags[i]]
    return {"ids": enc["input_ids"], "positions": positions, "labels": labels, "ex": ex}


def collate(items: list[dict]) -> dict:
    width = max(len(i["ids"]) for i in items)
    ids = torch.ones(len(items), width, dtype=torch.long)  # 1 is <pad> for both tokenizers
    mask = torch.zeros(len(items), width, dtype=torch.long)
    labels = torch.full((len(items), width), -100, dtype=torch.long)
    rows, risks, span_masks = [], [], []
    for r, item in enumerate(items):
        n = len(item["ids"])
        ids[r, :n] = torch.tensor(item["ids"])
        mask[r, :n] = 1
        labels[r, :n] = torch.tensor(item["labels"])
        for a, b, _, risk in item["ex"]["spans"]:
            m = torch.zeros(width)
            for p in item["positions"][a:b]:
                if p >= 0:
                    m[p] = 1
            if m.sum() > 0:
                rows.append(r)
                risks.append(RISKS.index(risk))
                span_masks.append(m)
    return {"ids": ids, "mask": mask, "labels": labels, "rows": torch.tensor(rows, dtype=torch.long),
            "risks": torch.tensor(risks, dtype=torch.long),
            "span_masks": torch.stack(span_masks) if span_masks else torch.zeros(0, width)}


def span_risk(risk_tok: torch.Tensor, rows: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    return (risk_tok[rows] * masks.unsqueeze(-1)).sum(1) / masks.sum(1, keepdim=True)


def merge_spans(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Join same-aspect neighbours at most MERGE_GAP words apart, then drop one-word leftovers."""
    out: list[list] = []
    for a, b, aspect in sorted(spans):
        if out and out[-1][2] == aspect and a - out[-1][1] <= MERGE_GAP:
            out[-1][1] = b
        else:
            out.append([a, b, aspect])
    return [(a, b, aspect) for a, b, aspect in out if b - a >= MIN_WORDS]


def decode(tag_ids: list[int], tags: list[str]) -> list[tuple[int, int, str]]:
    """Spans (start, end, aspect) from word tags; an I- tag that continues nothing opens a span."""
    spans, start, aspect = [], None, None
    for i, t in enumerate([*tag_ids, 0]):
        tag = tags[t]
        kind, cur = (tag[0], tag[2:]) if t else ("O", None)
        if start is not None and (kind != "I" or cur != aspect):
            spans.append((start, i, aspect))
            start = None
        if kind != "O" and start is None:
            start, aspect = i, cur
    return spans


def overlap_ok(p, g) -> bool:
    inter = min(p[1], g[1]) - max(p[0], g[0])
    return inter > 0 and inter >= 0.5 * max(p[1] - p[0], g[1] - g[0])


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return {"p": round(p, 4), "r": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "n_gold": n_gold}


def macro_f1(gold: list[int], pred: list[int]) -> dict:
    out = {}
    for i, name in enumerate(RISKS):
        tp = sum(g == i and p == i for g, p in zip(gold, pred))
        out[name] = prf(tp, sum(p == i for p in pred), sum(g == i for g in gold))
    return {"macro_f1": round(float(np.mean([v["f1"] for v in out.values()])), 4), **out}


def word_level(preds: list[dict]) -> dict:
    """Is each word inside a claim, and of the right aspect: free of boundary strictness."""
    tp = n_pred = n_gold = 0
    for d in preds:
        gold = {i: s[2] for s in d["gold"] for i in range(s[0], s[1])}
        pred = {i: s[2] for s in d["pred"] for i in range(s[0], s[1])}
        n_pred += len(pred)
        n_gold += len(gold)
        tp += sum(gold.get(i) == aspect for i, aspect in pred.items())
    return prf(tp, n_pred, n_gold)


def score(preds: list[dict]) -> dict:
    """preds: {"gold": [(a, b, aspect, risk)], "pred": [(a, b, aspect, risk)], "gold_risk_pred": [risk]}."""
    tp_strict = tp_partial = n_pred = n_gold = 0
    per: dict[str, list[int]] = {a: [0, 0, 0, 0] for a in ASPECTS}  # strict tp, partial tp, pred, gold
    risk_gold, risk_pred, e2e_gold, e2e_pred = [], [], [], []
    has_gold = has_pred = has_both = 0
    for d in preds:
        gold, pred = d["gold"], d["pred"]
        n_pred += len(pred)
        n_gold += len(gold)
        has_gold += bool(gold)
        has_pred += bool(pred)
        has_both += bool(gold) and bool(pred)
        for s in pred:
            per[s[2]][2] += 1
        for s in gold:
            per[s[2]][3] += 1
        exact = {tuple(g[:3]) for g in gold} & {tuple(p[:3]) for p in pred}
        tp_strict += len(exact)
        for e in exact:
            per[e[2]][0] += 1
        unused = list(gold)
        for p in pred:
            match = next((g for g in unused if g[2] == p[2] and overlap_ok(p, g)), None)
            if match:
                unused.remove(match)
                tp_partial += 1
                per[p[2]][1] += 1
                e2e_gold.append(RISKS.index(match[3]))
                e2e_pred.append(RISKS.index(p[3]))
        risk_gold += [RISKS.index(g[3]) for g in gold]
        risk_pred += [RISKS.index(r) for r in d["gold_risk_pred"]]
    return {"strict": prf(tp_strict, n_pred, n_gold), "partial": prf(tp_partial, n_pred, n_gold),
            "word_level": word_level(preds), "utterance_has_claim": prf(has_both, has_pred, has_gold),
            "per_aspect": {a: {"strict": prf(v[0], v[2], v[3])["f1"], "partial": prf(v[1], v[2], v[3])["f1"],
                               "n_gold": v[3]} for a, v in per.items()},
            "risk_on_gold_spans": macro_f1(risk_gold, risk_pred),
            "risk_end_to_end": macro_f1(e2e_gold, e2e_pred)}


def word_outputs(item: dict, tag_logits: np.ndarray, risk_tok: np.ndarray, scheme: str) -> dict:
    """Word tags, then spans with risk, for one example; words lost to truncation count as O."""
    pos = item["positions"]
    tags = [int(tag_logits[p].argmax()) if p >= 0 else 0 for p in pos]

    def risk(a: int, b: int) -> str:
        ps = [p for p in pos[a:b] if p >= 0]
        return RISKS[int(risk_tok[ps].mean(0).argmax())] if ps else RISKS[0]

    ex = item["ex"]
    return {"id": ex["id"], "gold": [tuple(s) for s in ex["spans"]],
            "pred": [(a, b, asp, risk(a, b)) for a, b, asp in merge_spans(decode(tags, SCHEMES[scheme]))],
            "gold_risk_pred": [risk(s[0], s[1]) for s in ex["spans"]]}


@torch.no_grad()
def evaluate(model, items: list[dict], scheme: str) -> list[dict]:
    model.eval()
    out = []
    for i in range(0, len(items), 32):
        chunk = items[i:i + 32]
        b = collate(chunk)
        tags, risk = model(b["ids"].to(DEVICE), b["mask"].to(DEVICE))
        tags, risk = tags.float().cpu().numpy(), risk.float().cpu().numpy()
        out += [word_outputs(item, tags[r], risk[r], scheme) for r, item in enumerate(chunk)]
    return out


def train_run(name: str, context: int, seed: int, scheme: str, train_ex: list[dict], val_ex: list[dict]):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
    train_items = [encode(tokenizer, e, context, scheme) for e in train_ex]
    val_items = [encode(tokenizer, e, context, scheme) for e in val_ex]
    n_tags = len(SCHEMES[scheme])
    model = T2(name, n_tags).to(DEVICE)
    steps = math.ceil(len(train_items) / BATCH) * EPOCHS
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    counts = np.bincount([RISKS.index(s[3]) for e in train_ex for s in e["spans"]], minlength=len(RISKS))
    risk_weight = torch.tensor(np.sqrt(counts.sum() / (len(RISKS) * counts)), dtype=torch.float, device=DEVICE)
    tag_loss = nn.CrossEntropyLoss(ignore_index=-100)
    risk_loss = nn.CrossEntropyLoss(weight=risk_weight)
    best, best_state, best_preds = None, None, None
    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        random.shuffle(train_items)
        total = 0.0
        for i in range(0, len(train_items), BATCH):
            b = collate(train_items[i:i + BATCH])
            tags, risk = model(b["ids"].to(DEVICE), b["mask"].to(DEVICE))
            loss = tag_loss(tags.view(-1, n_tags), b["labels"].view(-1).to(DEVICE))
            if len(b["rows"]):
                loss = loss + risk_loss(span_risk(risk, b["rows"].to(DEVICE), b["span_masks"].to(DEVICE)),
                                        b["risks"].to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        preds = evaluate(model, val_items, scheme)
        m = score(preds)
        print(f"{name} ctx{context} seed{seed} {scheme} epoch {epoch + 1}: loss {total / (len(train_items) / BATCH):.3f} "
              f"strict {m['strict']['f1']} partial {m['partial']['f1']} word {m['word_level']['f1']} "
              f"risk {m['risk_on_gold_spans']['macro_f1']} ({time.time() - t0:.0f} s)", flush=True)
        if best is None or m["partial"]["f1"] > best["partial"]["f1"]:
            best = {**m, "epoch": epoch + 1}
            best_preds = preds
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best["seconds"] = round(time.time() - t0)
    return best, best_state, best_preds, tokenizer, val_items


def export_onnx(name: str, state: dict, tokenizer, context: int, scheme: str, val_items: list[dict]) -> dict:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out = f"{OUT}/model"
    os.makedirs(out, exist_ok=True)
    model = T2(name, len(SCHEMES[scheme]))
    model.load_state_dict(state)
    model.eval()
    fp32 = "/kaggle/working/model.onnx"
    dummy = (torch.ones(2, 16, dtype=torch.long), torch.ones(2, 16, dtype=torch.long))
    torch.onnx.export(model, dummy, fp32, input_names=["input_ids", "attention_mask"],
                      output_names=["tag_logits", "risk_logits"], opset_version=17, dynamo=False,
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    "tag_logits": {0: "batch", 1: "seq"}, "risk_logits": {0: "batch", 1: "seq"}})
    quantize_dynamic(fp32, f"{out}/model.int8.onnx", weight_type=QuantType.QInt8)
    tokenizer.save_pretrained(out)
    json.dump({"encoder": name, "context": context, "max_len": MAX_LEN, "max_context_words": MAX_CONTEXT_WORDS,
               "tags": SCHEMES[scheme], "risks": RISKS, "merge_gap": MERGE_GAP, "min_words": MIN_WORDS},
              open(f"{out}/t2.json", "w"), indent=1)
    session = ort.InferenceSession(f"{out}/model.int8.onnx", providers=["CPUExecutionProvider"])
    preds, t0 = [], time.time()
    for i in range(0, len(val_items), 8):
        chunk = val_items[i:i + 8]
        b = collate(chunk)
        tags, risk = session.run(None, {"input_ids": b["ids"].numpy(), "attention_mask": b["mask"].numpy()})
        preds += [word_outputs(item, tags[r], risk[r], scheme) for r, item in enumerate(chunk)]
    seconds = time.time() - t0
    return {**score(preds), "cpu_ms_per_utterance_kaggle": round(1000 * seconds / len(val_items), 1)}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    print("device", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "", flush=True)
    path = glob.glob("/kaggle/input/**/claims.jsonl", recursive=True)[0]
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    train_ex = [r for r in rows if r["fold"] == "train"]
    val_ex = [r for r in rows if r["fold"] in ("val", "dev")]
    print(len(train_ex), "train", len(val_ex), "val", flush=True)
    results, chosen = {}, None
    for name, context, seed, scheme in RUNS:
        key = f"{name.split('/')[-1]}_ctx{context}_seed{seed}_{scheme}"
        best, state, preds, tokenizer, val_items = train_run(name, context, seed, scheme, train_ex, val_ex)
        results[key] = best
        json.dump({"runs": results}, open(f"{OUT}/metrics.json", "w"), indent=1)
        if chosen is None or best["partial"]["f1"] > chosen[0]["partial"]["f1"]:
            chosen = (best, state, preds, tokenizer, val_items, name, context, scheme, key)
        del state
        torch.cuda.empty_cache()
    best, state, preds, tokenizer, val_items, name, context, scheme, key = chosen
    words = {r["id"]: r["words"] for r in val_ex}
    with open(f"{OUT}/val_predictions.jsonl", "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps({**p, "words": words[p["id"]]}, ensure_ascii=False) + "\n")
    summary = {"runs": results, "exported": key}
    try:
        summary["onnx_int8"] = export_onnx(name, state, tokenizer, context, scheme, val_items)
    except Exception as e:  # keep the training numbers if the export fails
        summary["onnx_error"] = repr(e)
        torch.save(state, f"{OUT}/state.pt")
    json.dump(summary, open(f"{OUT}/metrics.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1)[:2000])


if __name__ == "__main__":
    main()
