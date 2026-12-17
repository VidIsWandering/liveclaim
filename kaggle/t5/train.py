"""Kaggle kernel: T5 intent classifier (docs/models.md T5). Fine-tunes an encoder to put a viewer comment in one of
four intents, with or without the seller's last two utterances as a second segment (keyword answers such as "0đ"
mean what the seller just asked for), over a few seeds; the best run on dev is exported to ONNX int8 for the
Spark UDF.

Input dataset: comments.jsonl from `scripts/layer_c.py` (`training_rows`): train (owner, Opus-audited and sure
Haiku labels) and dev (owner-reviewed). Test is not uploaded. Output in /kaggle/working/t5: metrics.json,
dev_predictions.jsonl, and model/ (model.int8.onnx, tokenizer files, t5.json).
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
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

INTENTS = ["HOI_THONG_TIN", "Y_DINH_MUA", "NGHI_NGO_PHAN_ANH", "KHAC"]
MAX_LEN = 128
EPOCHS = int(os.environ.get("EPOCHS", "8"))
BATCH = 32
LR = 3e-5
OUT = "/kaggle/working/t5"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RUNS = [  # encoder, seller speech as a second segment, seed
    # version 2 (07/12): visobert ctx0 and ctx1 x seeds 13, 42, 7; xlm-roberta-base ctx0 and ctx1 seed 13
    # version 3: the seeds xlm-roberta-base ctx1 lacked, ctx0 once more, and the best visobert run, so the
    # exported run is the best of comparable runs
    # version 4: the configuration chosen by the mean over seeds (visobert ctx0, 0.622 +- 0.006; xlm-roberta-base
    # swung from 0.43 to 0.67 across seeds and often lost NGHI_NGO_PHAN_ANH), its best seed, exported alone
    ("uitnlp/visobert", False, 42),
]


class Logits(nn.Module):
    """Returns plain logits, so the ONNX graph has one output."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def encode(tokenizer, rows: list[dict], context: bool) -> list[dict]:
    out = []
    for r in rows:
        if context:
            enc = tokenizer(r["text"], r["said"] or "-", truncation="only_second", max_length=MAX_LEN)
        else:
            enc = tokenizer(r["text"], truncation=True, max_length=MAX_LEN)
        out.append({"id": r["id"], "ids": enc["input_ids"], "label": INTENTS.index(r["intent"]),
                    "weight": 1 + r["copies"]})
    return out


def collate(items: list[dict], pad: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = max(len(i["ids"]) for i in items)
    ids = torch.full((len(items), n), pad, dtype=torch.long)
    mask = torch.zeros((len(items), n), dtype=torch.long)
    for k, i in enumerate(items):
        ids[k, :len(i["ids"])] = torch.tensor(i["ids"])
        mask[k, :len(i["ids"])] = 1
    return ids, mask, torch.tensor([i["label"] for i in items])


def macro_f1(gold: list[int], pred: list[int], weight: list[int] | None = None) -> dict:
    weight = weight or [1] * len(gold)
    per = {}
    for c, name in enumerate(INTENTS):
        tp = sum(w for g, p, w in zip(gold, pred, weight) if g == c and p == c)
        fp = sum(w for g, p, w in zip(gold, pred, weight) if g != c and p == c)
        fn = sum(w for g, p, w in zip(gold, pred, weight) if g == c and p != c)
        prec, rec = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
        per[name] = {"p": round(prec, 3), "r": round(rec, 3), "f1": round(2 * prec * rec / (prec + rec) if prec + rec else 0.0, 3),
                     "n": sum(w for g, w in zip(gold, weight) if g == c)}
    present = [v["f1"] for v in per.values() if v["n"]]
    return {"macro_f1": round(sum(present) / len(present), 4), "per_class": per}


def predict(model, items: list[dict], pad: int) -> list[int]:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(items), 64):
            ids, mask, _ = collate(items[i:i + 64], pad)
            out += model(ids.to(DEVICE), mask.to(DEVICE)).argmax(-1).tolist()
    return out


def train_run(name: str, context: bool, seed: int, train_rows: list[dict], dev_rows: list[dict]):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
    pad = tokenizer.pad_token_id
    train_items, dev_items = encode(tokenizer, train_rows, context), encode(tokenizer, dev_rows, context)
    model = Logits(AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(INTENTS))).to(DEVICE)
    steps = math.ceil(len(train_items) / BATCH) * EPOCHS
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    counts = np.bincount([i["label"] for i in train_items], minlength=len(INTENTS)).clip(min=1)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(np.sqrt(counts.sum() / (len(INTENTS) * counts)),
                                                      dtype=torch.float, device=DEVICE))
    gold = [i["label"] for i in dev_items]
    weights = [i["weight"] for i in dev_items]
    best, best_state, best_pred = None, None, None
    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        random.shuffle(train_items)
        total = 0.0
        for i in range(0, len(train_items), BATCH):
            ids, mask, labels = collate(train_items[i:i + BATCH], pad)
            loss = loss_fn(model(ids.to(DEVICE), mask.to(DEVICE)), labels.to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        pred = predict(model, dev_items, pad)
        m = macro_f1(gold, pred)
        print(f"{name} ctx={context} seed{seed} epoch {epoch + 1}: loss {total / math.ceil(len(train_items) / BATCH):.3f} "
              f"dev macro-F1 {m['macro_f1']} ({time.time() - t0:.0f} s)", flush=True)
        if best is None or m["macro_f1"] > best["macro_f1"]:
            best = {**m, "epoch": epoch + 1, "with_copies": macro_f1(gold, pred, weights)["macro_f1"]}
            best_pred = pred
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best["seconds"] = round(time.time() - t0)
    return best, best_state, best_pred, tokenizer, dev_items


def export_onnx(name: str, context: bool, state: dict, tokenizer, dev_items: list[dict]) -> dict:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out = f"{OUT}/model"
    os.makedirs(out, exist_ok=True)
    model = Logits(AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(INTENTS)))
    model.load_state_dict(state)
    model.eval()
    fp32 = "/kaggle/working/model.onnx"
    dummy = (torch.ones(2, 16, dtype=torch.long), torch.ones(2, 16, dtype=torch.long))
    torch.onnx.export(model, dummy, fp32, input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      opset_version=17, dynamo=False,
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    "logits": {0: "batch"}})
    quantize_dynamic(fp32, f"{out}/model.int8.onnx", weight_type=QuantType.QInt8)
    tokenizer.save_pretrained(out)
    json.dump({"encoder": name, "context": context, "max_len": MAX_LEN, "intents": INTENTS,
               "context_note": "second segment: the seller's last two utterances joined by ' / ', last 300 chars"},
              open(f"{out}/t5.json", "w"), indent=1)
    session = ort.InferenceSession(f"{out}/model.int8.onnx", providers=["CPUExecutionProvider"])
    pred, t0 = [], time.time()
    for i in range(0, len(dev_items), 8):
        ids, mask, _ = collate(dev_items[i:i + 8], tokenizer.pad_token_id)
        pred += session.run(None, {"input_ids": ids.numpy(), "attention_mask": mask.numpy()})[0].argmax(-1).tolist()
    seconds = time.time() - t0
    return {**macro_f1([i["label"] for i in dev_items], pred),
            "cpu_ms_per_comment_kaggle": round(1000 * seconds / len(dev_items), 2)}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    print("device", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "", flush=True)
    path = glob.glob("/kaggle/input/**/comments.jsonl", recursive=True)[0]
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    print(len(train_rows), "train", len(dev_rows), "dev", flush=True)
    results, chosen = {}, None
    for name, context, seed in RUNS:
        key = f"{name.split('/')[-1]}_ctx{int(context)}_seed{seed}"
        best, state, pred, tokenizer, dev_items = train_run(name, context, seed, train_rows, dev_rows)
        results[key] = best
        json.dump({"runs": results}, open(f"{OUT}/metrics.json", "w"), indent=1)
        if chosen is None or best["macro_f1"] > chosen[0]["macro_f1"]:
            chosen = (best, state, pred, tokenizer, dev_items, name, context, key)
        del state
        torch.cuda.empty_cache()
    best, state, pred, tokenizer, dev_items, name, context, key = chosen
    with open(f"{OUT}/dev_predictions.jsonl", "w", encoding="utf-8") as f:
        for item, p in zip(dev_items, pred):
            f.write(json.dumps({"id": item["id"], "gold": INTENTS[item["label"]], "pred": INTENTS[p]}) + "\n")
    groups: dict = {}
    for k, v in results.items():
        groups.setdefault(k.rsplit("_seed", 1)[0], []).append(v["macro_f1"])
    summary = {"runs": results, "exported": key,
               "by_config": {g: {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4), "n": len(v)}
                             for g, v in groups.items()}}
    try:
        summary["onnx_int8"] = export_onnx(name, context, state, tokenizer, dev_items)
    except Exception as e:  # keep the training numbers if the export fails
        summary["onnx_error"] = repr(e)
        torch.save(state, f"{OUT}/state.pt")
    json.dump(summary, open(f"{OUT}/metrics.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
