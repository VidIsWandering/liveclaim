"""Kaggle kernel: T3 speech-product matcher (docs/models.md T3, 07/12).

A bi-encoder scores the seller's last utterances against the names of the window's catalog, so the tracker can see
when the pinned card is not the product being talked about. Trained with a softmax over the window's named products
(every size variant of the gold counts as right, guideline v15 §2.5). The train and val channels are split in folds
for out-of-fold scores, on which the HMM's weights are picked locally; the final model, trained on all of them for
the epoch count the folds chose, scores dev. Test is not uploaded.

Input dataset: windows.jsonl from `scripts/kaggle_t3.py`. Output in /kaggle/working/t3: metrics.json,
scores_oof_<model>.jsonl (train and val, out of fold), scores_dev_<model>.jsonl, and model/ for the chosen encoder
(model.int8.onnx, tokenizer files, t3match.json).
"""

import glob
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

CTX = 3  # utterances of speech per query, the current one last
MAX_Q, MAX_P = 160, 64
EPOCHS = int(os.environ.get("EPOCHS", "4"))
BATCH = 16
LR = 3e-5
SCALE = 20.0
FOLDS = 4
SEED = 42
MODELS = ["intfloat/multilingual-e5-small", "intfloat/multilingual-e5-base"]
OUT = "/kaggle/working/t3"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":  # the CPU fallback kernel (scripts/kaggle_t3.py --cpu): the base model would take most of a day
    MODELS = MODELS[:1]


def same(a: str, b: str, variants: dict) -> bool:
    return variants.get(a, a) == variants.get(b, b)


def named(w: dict) -> list[int]:
    return [i for i, n in enumerate(w["names"]) if n and n != "?"]


def ids_of(tok, prefix: str, text: str, max_len: int, keep_end: bool) -> list[int]:
    """Prefix kept whole; a long query keeps its end (the current utterance), a long name its start."""
    pre = tok(prefix, add_special_tokens=False)["input_ids"]
    body = tok(text, add_special_tokens=False)["input_ids"]
    room = max_len - 2 - len(pre)
    body = body[-room:] if keep_end else body[:room]
    return [tok.cls_token_id, *pre, *body, tok.sep_token_id]  # <s> ... </s> for the XLM-R vocabulary of e5


class Encoder(nn.Module):
    """Mean-pooled, normalised embedding, as e5 is used; the ONNX graph has this one output."""

    def __init__(self, name: str):
        super().__init__()
        self.model = AutoModel.from_pretrained(name)

    def forward(self, input_ids, attention_mask):
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        vector = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return nn.functional.normalize(vector, dim=-1)


def pad_batch(rows: list[list[int]], pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(map(len, rows))
    ids = torch.full((len(rows), n), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), n), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
        mask[i, :len(r)] = 1
    return ids.to(DEVICE), mask.to(DEVICE)


class Data:
    def __init__(self, windows: list[dict], tok):
        self.w = windows
        self.pad = tok.pad_token_id
        self.q = [[ids_of(tok, "query: ", " ".join(w["texts"][max(0, u - CTX + 1):u + 1]), MAX_Q, True)
                   for u in range(len(w["texts"]))] for w in windows]
        self.p = [[ids_of(tok, "passage: ", w["names"][i], MAX_P, False) for i in named(w)] for w in windows]

    def examples(self, idx: list[int]) -> list[tuple[int, int, list[int]]]:
        out = []
        for wi in idx:
            w = self.w[wi]
            cand = named(w)
            if len(cand) < 2:
                continue
            for u, g in enumerate(w["gold"]):
                if g not in w["codes"]:
                    continue
                pos = [k for k, i in enumerate(cand) if same(w["codes"][i], g, w["variants"])]
                if pos and len(pos) < len(cand):
                    out.append((wi, u, pos))
        return out


def batches(examples: list, rng: random.Random) -> list[tuple[int, list]]:
    """Batches of one window each, so the window's names are encoded once per step."""
    by_window: dict[int, list] = {}
    for wi, u, pos in examples:
        by_window.setdefault(wi, []).append((u, pos))
    out = []
    for wi, items in by_window.items():
        rng.shuffle(items)
        out += [(wi, items[i:i + BATCH]) for i in range(0, len(items), BATCH)]
    rng.shuffle(out)
    return out


@torch.no_grad()
def encode(model, rows: list[list[int]], pad: int) -> torch.Tensor:
    out = [model(*pad_batch(rows[i:i + 64], pad)) for i in range(0, len(rows), 64)]
    return torch.cat(out).float()


@torch.no_grad()
def score(model, data: Data, idx: list[int]) -> dict[int, np.ndarray]:
    """Cosine of every utterance's query with every named product; NaN where the name is unknown."""
    model.eval()
    out = {}
    for wi in idx:
        w = data.w[wi]
        cand = named(w)
        full = np.full((len(w["texts"]), len(w["codes"])), np.nan, dtype=np.float32)
        if cand:
            s = encode(model, data.q[wi], data.pad) @ encode(model, data.p[wi], data.pad).T
            full[:, cand] = s.cpu().numpy()
        out[wi] = full
    return out


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    a, b = np.array(pos)[:, None], np.array(neg)[None]
    return round(float((a > b).mean() + 0.5 * (a == b).mean()), 4)


def metrics(data: Data, scores: dict[int, np.ndarray]) -> dict:
    """Top-1 over named products for utterances and claims whose product is named, and how well 'another product
    beats the pinned card' (mean over the last K utterances) separates wrong pins from right ones."""
    n = {"utt": 0, "utt_hit": 0, "claim": 0, "claim_hit": 0}
    sep: dict[int, tuple[list, list]] = {1: ([], []), 5: ([], []), 10: ([], [])}
    for wi, s in scores.items():
        w = data.w[wi]
        cand = set(named(w))
        if len(cand) < 2:
            continue
        idx = {c: i for i, c in enumerate(w["codes"])}

        def top(u: int) -> str:
            return w["codes"][int(np.nanargmax(s[u]))]

        for u, g in enumerate(w["gold"]):
            if idx.get(g) in cand:
                n["utt"] += 1
                n["utt_hit"] += same(top(u), g, w["variants"])
        for u, g in w["claims"]:
            if idx.get(g) in cand:
                n["claim"] += 1
                n["claim_hit"] += same(top(u), g, w["variants"])
            p = w["pins"][u]
            if idx.get(p) in cand and g in idx:
                wrong = not same(p, g, w["variants"])
                for k, (bad, good) in sep.items():
                    m = np.nanmean(s[max(0, u - k + 1):u + 1], 0)
                    d = float(np.nanmax(np.delete(m, idx[p])) - m[idx[p]])
                    (bad if wrong else good).append(d)
    return {"utt_top1": round(n["utt_hit"] / max(1, n["utt"]), 4), "n_utt": n["utt"],
            "claim_top1": round(n["claim_hit"] / max(1, n["claim"]), 4), "n_claim": n["claim"],
            "wrong_pin_auc": {k: auc(*v) for k, v in sep.items()}, "n_wrong_pin": len(sep[1][0]),
            "n_right_pin": len(sep[1][1])}


def train(name: str, data: Data, train_idx: list[int], epochs: int, eval_idx: list[int]):
    """Fine-tunes `name` on the windows in train_idx; scores eval_idx after each epoch."""
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = Encoder(name).to(DEVICE)
    examples = data.examples(train_idx)
    steps = epochs * len(batches(examples, random.Random(0)))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    per_epoch = []
    for _ in range(epochs):
        model.train()
        for wi, items in batches(examples, rng):
            q_ids, q_mask = pad_batch([data.q[wi][u] for u, _ in items], data.pad)
            p_ids, p_mask = pad_batch(data.p[wi], data.pad)
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                logits = SCALE * model(q_ids, q_mask) @ model(p_ids, p_mask).T
            logits = logits.float()
            positive = torch.zeros_like(logits, dtype=torch.bool)
            for r, (_, pos) in enumerate(items):
                positive[r, pos] = True
            loss = (torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~positive, -1e4), 1)).mean()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        per_epoch.append(score(model, data, eval_idx) if eval_idx else {})
    return model, per_epoch


def save_scores(path: str, data: Data, scores: dict[int, np.ndarray]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for wi, s in scores.items():
            rows = [[None if np.isnan(x) else round(float(x), 5) for x in row] for row in s]
            f.write(json.dumps({"id": data.w[wi]["id"], "codes": data.w[wi]["codes"], "scores": rows}) + "\n")


def export_onnx(name: str, model, tok, data: Data, dev_idx: list[int]) -> dict:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out = f"{OUT}/model"
    os.makedirs(out, exist_ok=True)
    model = model.float().cpu().eval()
    fp32 = "/kaggle/working/t3_model.onnx"
    dummy = (torch.ones(2, 16, dtype=torch.long), torch.ones(2, 16, dtype=torch.long))
    torch.onnx.export(model, dummy, fp32, input_names=["input_ids", "attention_mask"], output_names=["embedding"],
                      opset_version=17, dynamo=False,
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    "embedding": {0: "batch"}})
    quantize_dynamic(fp32, f"{out}/model.int8.onnx", weight_type=QuantType.QInt8)
    tok.save_pretrained(out)
    json.dump({"encoder": name, "ctx": CTX, "max_query": MAX_Q, "max_passage": MAX_P, "query_prefix": "query: ",
               "passage_prefix": "passage: ", "scale": SCALE,
               "note": "query: the last ctx utterances joined by spaces, keeping the end; one text per call"},
              open(f"{out}/t3match.json", "w"), indent=1)
    # int8 on CPU, one text per call as in Spark, on the dev windows: the same metrics as the torch model
    session = ort.InferenceSession(f"{out}/model.int8.onnx", providers=["CPUExecutionProvider"])

    def run(rows: list[list[int]]) -> np.ndarray:
        return np.stack([session.run(None, {"input_ids": np.array([r]), "attention_mask": np.ones((1, len(r)),
                                                                                                  dtype=np.int64)})[0][0]
                         for r in rows])

    t0, n_q, scores = time.time(), 0, {}
    for wi in dev_idx:
        w = data.w[wi]
        cand = named(w)
        full = np.full((len(w["texts"]), len(w["codes"])), np.nan, dtype=np.float32)
        if cand:
            full[:, cand] = run(data.q[wi]) @ run(data.p[wi]).T
            n_q += len(w["texts"])
        scores[wi] = full
    return {**metrics(data, scores), "cpu_ms_per_query_kaggle": round(1000 * (time.time() - t0) / max(1, n_q), 2)}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    print("device", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "", flush=True)
    path = glob.glob("/kaggle/input/**/windows.jsonl", recursive=True)[0]
    windows = [json.loads(line) for line in open(path, encoding="utf-8")]
    fit = [i for i, w in enumerate(windows) if w["fold"] in ("train", "val")]
    dev = [i for i, w in enumerate(windows) if w["fold"] == "dev"]
    channels = sorted({windows[i]["channel"] for i in fit})
    random.Random(SEED).shuffle(channels)
    fold_of = {c: k % FOLDS for k, c in enumerate(channels)}
    print(len(fit), "train+val windows,", len(dev), "dev windows,", len(channels), "channels", flush=True)
    summary, chosen = {"ctx": CTX, "epochs": EPOCHS, "lr": LR, "scale": SCALE, "folds": FOLDS, "models": {}}, None
    for name in MODELS:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(name)
        data = Data(windows, tok)
        oof: list[dict[int, np.ndarray]] = [{} for _ in range(EPOCHS)]
        for k in range(FOLDS):
            held = [i for i in fit if fold_of[windows[i]["channel"]] == k]
            _, per_epoch = train(name, data, [i for i in fit if i not in held], EPOCHS, held)
            for e, s in enumerate(per_epoch):
                oof[e].update(s)
            torch.cuda.empty_cache()
        by_epoch = [metrics(data, s) for s in oof]
        best = int(np.argmax([m["claim_top1"] for m in by_epoch]))
        model, _ = train(name, data, fit, best + 1, [])
        dev_scores = score(model, data, dev)
        short = name.split("/")[-1]
        save_scores(f"{OUT}/scores_oof_{short}.jsonl", data, oof[best])
        save_scores(f"{OUT}/scores_dev_{short}.jsonl", data, dev_scores)
        result = {"oof_by_epoch": by_epoch, "epochs_chosen": best + 1, "oof": by_epoch[best],
                  "dev": metrics(data, dev_scores), "minutes": round((time.time() - t0) / 60, 1)}
        summary["models"][short] = result
        json.dump(summary, open(f"{OUT}/metrics.json", "w"), indent=1)
        print(short, json.dumps({k: v for k, v in result.items() if k != "oof_by_epoch"}), flush=True)
        if chosen is None or result["oof"]["claim_top1"] > chosen[0]:
            chosen = (result["oof"]["claim_top1"], name, model.cpu(), tok, data)
        else:
            del model
        torch.cuda.empty_cache()
    _, name, model, tok, data = chosen
    summary["exported"] = name
    try:
        summary["onnx_int8_dev"] = export_onnx(name, model, tok, data, dev)
    except Exception as e:  # keep the training numbers if the export fails
        summary["onnx_error"] = repr(e)
    json.dump(summary, open(f"{OUT}/metrics.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "models"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
