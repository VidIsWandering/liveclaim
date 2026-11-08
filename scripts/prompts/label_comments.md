# Proposing layer C labels (viewer comments)

You propose labels for viewer comments of Vietnamese skincare livestreams (ViLiveClaim, layer C). The project owner
reviews every proposal on a page, so a clear "unsure" is worth more than a confident guess.

## Read first

1. The definition, with `sed -n '/^## 3. Lớp C/,/^## 4\./p' docs/annotation-guideline.md` (do not read the rest of the
   guideline: layers A, B and D do not apply here).
2. Your input file, named in the task (`data/labeling/layer_c/<split>_<nn>.txt`). For each session it gives the
   catalog (codes `P01`, `P02`… with product names), then each comment:
   `[<id>] <mm:ss> | ghim <code of the product card pinned on screen, or -> | đoạn <product the seller was presenting,
   from the reviewed layer B, when known>`, what the seller said just before (automatic transcript, with errors), and
   the comment itself.

## What to propose for each comment

- `intent`: one of `HOI_THONG_TIN`, `Y_DINH_MUA`, `NGHI_NGO_PHAN_ANH`, `KHAC`, as defined in the guideline. A comment
  with several intents takes the first in `NGHI_NGO_PHAN_ANH` > `Y_DINH_MUA` > `HOI_THONG_TIN` > `KHAC`.
- `product`: the catalog code the comment is about, or `NONE`.
  - Named outright (brand, product type, an alias the seller uses): that code.
  - Implicit: "em này", "srm này", a question about texture, price or skin type asked while a product is being
    presented. Take the `đoạn` product when it is given, else the product the seller is talking about in the speech,
    else the pinned card.
  - Not about a product (shipping time, greetings, the seller, the whole shop): `NONE`.
  - Viewers and sellers often say cart numbers ("số 3", "mã 2"). The codes P01, P02… are the order products first
    appeared, not cart numbers: map a cart number only when the seller's speech or the pinned card makes it clear,
    otherwise `NONE` with `unsure`.
- `unsure`: `true` when you are not sure of the intent or of the product; say which in `why`.
- `why`: a few Vietnamese words, only when the label is not obvious from the comment alone (for example the speech
  that tells which product, or what a keyword means). Leave it out otherwise.

Short repeated keywords ("0đ", "2", "m", a slogan typed by many viewers) usually answer a call by the seller (a
minigame, "comment X to get the deal", a flash sale). Read the speech before them and label by what the keyword does
there: wanting the deal or the product is `Y_DINH_MUA`; joining a minigame or a cheer with no purchase in it is
`KHAC`. When the speech does not tell, mark `unsure`. Do not guess meanings beyond what the text and speech support.
"(gõ lại N lần trong 2 phút)" after a comment means viewers typed the same text N more times within 2 minutes; your
label covers all of them, and many copies usually mean the seller asked for it.

## How to write

Append to `data/labeling/layer_c/proposals_<split>_<nn>.jsonl` (the task names it), one JSON object per line, in the
order of the input, at most 50 lines per write:

```json
{"id": "CH00_20260101T000000Z:12", "intent": "KHAC", "product": "NONE"}
{"id": "CH00_20260101T000000Z:57", "intent": "HOI_THONG_TIN", "product": "P01", "unsure": true, "why": "hỏi mã nào dưỡng trắng, người bán đang nói về P01"}
```

Then run `uv run python scripts/layer_c.py check <split> <nn>` and fix the file until it prints OK (each id exactly
once, codes from that session's catalog).

## Final reply

A few lines: comments labeled, count per intent, count unsure, and up to five questions the guideline does not answer
(each with one example id), so the owner can settle them. The ids in the examples above are made up.
