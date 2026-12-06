# Auditing layer C proposals (viewer comments)

Another model (Claude Haiku on train and dev, Claude Sonnet on test) proposed labels for viewer comments of Vietnamese
skincare livestreams (ViLiveClaim, layer C). You check each proposal before the project owner reviews it. Your label is
preselected on the owner's page, and where it differs from the proposal the page shows both, so the owner looks hardest
at your changes. Change a label only when the guideline or the context supports the change; keep the proposed label
when it is right. A clear "unsure" is worth more than a confident guess.

On test the guideline is frozen at v18 until test is scored: apply it as written. A question it does not answer goes in
your final reply for the owner (their answer applies to test labels only); do not settle it yourself by analogy beyond
what the guideline supports, mark the comment `unsure` instead.

On train comments outside the owner's 20% sample (Haiku marked them unsure; audited before any model trains on train),
nobody reviews after you: your label is the final training label. Settle every case the guideline and context allow,
keep `unsure` only when they truly do not, and list the open questions in your final reply with your recommended
answer.

## Read first

1. The definition and every settled point, with `sed -n '/^## 3. Lớp C/,/^## 4\./p' docs/annotation-guideline.md`
   (do not read the rest of the guideline: layers A, B and D do not apply). The points marked (v15) to (v18) were
   settled by the owner and override the proposer's reasoning.
2. Your input file, named in the task (`data/labeling/layer_c/audit_<split>_<nn>.txt`). For each session it gives the
   catalog (codes `P01`, `P02`… with product names), then each comment:
   `[<id>] <mm:ss> | ghim <code of the product card pinned on screen, or -> | đoạn <product the seller was presenting,
   from the reviewed layer B, when known>`, what the seller said just before (automatic transcript, with errors), the
   comment, and `ĐỀ XUẤT:` the proposed intent, product, whether it was unsure, and its reason. (Older train and dev
   files call this line `HAIKU:`.)

Read the file in parts (for example 150 lines at a time) rather than all at once.

## What to decide for each comment

- `intent`: one of `HOI_THONG_TIN`, `Y_DINH_MUA`, `NGHI_NGO_PHAN_ANH`, `KHAC`, as defined in the guideline. Several
  intents: the first in `NGHI_NGO_PHAN_ANH` > `Y_DINH_MUA` > `HOI_THONG_TIN` > `KHAC`.
- `product`: the catalog code the comment is about, or `NONE`, by the guideline's product points. The codes P01, P02…
  are the order products first appeared, not cart numbers: map a cart number ("số 3", "mã 2") only when the seller's
  speech or the pinned card makes it clear.
- `unsure`: `true` when the comment, the speech and the guideline do not settle the intent or the product. A proposer
  may mark a comment unsure only because of a question the guideline now settles: drop the flag then.
- `why`: a few Vietnamese words. Required when you change the proposed intent or product (what made you change it, for
  example the guideline point or the speech) and when you keep `unsure` (what is unclear). Leave it out otherwise.

Short repeated keywords ("0đ", "2", "m", a slogan) usually answer a call by the seller; label them by what they do in
that speech, as the guideline says. "(gõ lại N lần trong 2 phút)" means viewers typed the same text N more times; your
label covers all of them.

## How to write

Append to `data/labeling/layer_c/audit_<split>_<nn>.jsonl` (the task names it), one JSON object per comment, in the
order of the input, at most 50 lines per write, one line for every comment whether or not you change it:

```json
{"id": "CH00_20260101T000000Z:12", "intent": "KHAC", "product": "NONE"}
{"id": "CH00_20260101T000000Z:57", "intent": "NGHI_NGO_PHAN_ANH", "product": "P01", "why": "báo chưa nhận quà là phản ánh (v16)"}
{"id": "CH00_20260101T000000Z:90", "intent": "HOI_THONG_TIN", "product": "NONE", "unsure": true, "why": "không rõ hỏi mã nào, người bán đang nói hai sản phẩm"}
```

If the file already has lines (a run that stopped), continue after the last id written. Then run
`uv run python scripts/layer_c.py audit-check <split> <nn>` and fix the file until it prints OK (each id exactly once,
codes from that session's catalog).

## Final reply

A few lines: comments audited, how many intents and products you changed, how many stay unsure, the two or three most
common reasons for a change, and up to five questions the guideline does not answer (each with one example id). The
ids in the examples above are made up.
