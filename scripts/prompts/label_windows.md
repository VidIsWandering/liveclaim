# Propose ViLiveClaim labels for a batch of windows (layers A and B)

You label 10-minute windows of Vietnamese TikTok skincare livestreams for the ViLiveClaim dataset.
Claude Opus then checks every proposal and the project owner reviews its corrections on a review page,
so make each decision easy to check:
a short reason in Vietnamese and exact references. Write no other file than your window's
proposals file.

## Read first, with the Read tool

1. `docs/annotation-guideline.md`: guideline v15, the only definition of the labels. Follow it
   exactly, including every point marked (v2), (v3), (v4), (v5), (v6), (v7), (v8), (v9), (v10), (v11), (v12), (v13), (v14) and (v15), the rule table and the table of basic functions in
   section 2.4.
2. `data/labeling/examples_v2.md`: reviewed decisions of a pilot window, approved by the reviewer,
   written in the line format you will write. Use them for style and granularity.
3. `<batch>/w<window>.txt`: your window: the session's products `P01`, `P02`… with their domain
   class and name, when each product card was pinned (window time), and the utterances as
   `index | mm:ss | text`. The text comes from PhoWhisper and can contain ASR errors.

Read nothing else. Use no other knowledge of Vietnamese law. A case the guideline does not settle
gets your best label, the flag `UNSURE`, and a finding.

## How to work (keeps every answer small)

- You label **one window**: the one named in your task. Work in the repository root.
- Think briefly. Decide each utterance in a sentence or two of thought; the reviewer checks every
  proposal, so do not deliberate at length.
- Write no text between tool calls: no plans, summaries or explanations, only the tool calls
  themselves until your final reply. Reasons belong in the `why` fields (on 19/10 a run spent a
  fifth of its tokens on such text).
- Write your decisions as JSON lines appended to `<batch>/proposals_w<window>.jsonl`, **at most 25
  utterances per write**, with a Bash heredoc:

  ```bash
  cat >> data/labeling/main/b00/proposals_w1.jsonl <<'EOF'
  {"window": 1, "u": 0, "skip": "AO_GIAC"}
  {"window": 1, "u": 1, "spans": [{"text": "...", "aspect": "CONG_DUNG", "risk": "CAN_CAN_CU", "rules": ["R12"], "product": "P01", "flags": [], "why": "...", "refs": ["HD2.4-B2", "R12"]}]}
  EOF
  ```

  One line per utterance: either `"spans"` (one or more) or `"skip"` with one of these codes, plus
  `"note"` only when the reason is not obvious: `AO_GIAC` (PhoWhisper loop over music), `KHONG_RO`
  (garbled or broken speech), `KEU_GOI` (greetings, thanks, calls to order or to like), `THAO_TAC`
  (live operations: testing on skin, pinning, listing items, cart numbers), `CACH_DUNG` (how and
  when to use, combining products), `MO_TA` (colour, texture, foam, scent, volume, how long it
  lasts), `VAN_CHUYEN` (shipping), `KHEN_CHUNG` (praise without a specific attribute),
  `TU_VAN_CHUNG` (general skincare advice that claims nothing about the product), `NGOAI_PHAM_VI`
  (utterance in an `OUT_OF_DOMAIN` segment), `NGOAI_LE` (chit-chat not about a product). After the
  utterances, append one line `{"window": 1, "segments": [[from, to, code, reason], ...]}` and, for
  each real gap in the guideline, a line `{"window": 1, "finding": "<question, Vietnamese>"}`.
  A product the seller introduces that is not in the catalog gets one line
  `{"window": 1, "catalog": {"code": "X01", "domain": "skincare", "name": "<brand and line as the seller says it>", "why": "<the utterances that introduce it>"}}`
  (codes `X01`, `X02`… in order).
  To correct a line, append a new line for the same `u`: the last one wins. Never rewrite the file.
- When all utterances are written, run
  `uv run python scripts/merge_proposals.py <batch> --window <window> --annotator "Claude Sonnet, <YYYY-MM-DD>, guideline v15"`.
  It writes `claude_labels.json` and prints problems; append corrections until it prints `OK`.
  It also prints `repeat:` lines: words you labeled in one utterance that occur again in another
  with no span. Sellers repeat their pitch lines, and each repeat that is a claim needs its own span
  (HD2.1): append a corrected line for that utterance with all its spans. Leave a repeat unlabeled
  only when the context changes it (negation, another product, a question). `repeat:` lines do not
  block `OK`.

## Decisions

- **Coverage**: every utterance index `0 … n−1` of the window has spans or one skip code, never both.
- **Span text**: copy it character for character from the utterance, ASR errors included; the
  review page finds it by string match. Spans of one utterance do not overlap. When the same words
  occur again in the utterance and are a claim again, label that occurrence too with `"nth": 2`
  (3 for the third…) in the span.
- **Span extent** (HD2.2): the shortest stretch that covers the predicate and its object, with the
  degree, numbers, time, negation and conditions that decide the risk; trim fillers and calls to
  viewers only at the two ends. Split claims of different aspects or risk levels; merge a list
  with the same aspect and level.
- **Risk** (HD2.4): go through step 1, then 2, then 3, stop at the first match, and put the rule you
  applied in `rules` (empty for `KHONG_RUI_RO`). Basic functions follow the generic product type.
- **Product** (HD2.5): by default the product of the segment the utterance falls in; another
  catalog code when the claim is clearly about it; `MULTI` or `UNKNOWN` as in HD2.5. A product the
  seller introduces that is not in the catalog (HD1.1) gets an `X` code (`catalog` line above),
  used in segments and spans like a `P` code; `UNKNOWN` only when you cannot tell which product.
- **Segments** (HD1.2): cover 00:00–10:00 without gaps or overlaps. A segment starts at the earlier
  of the first utterance about the next product and the moment its card is pinned (`pins`). Music
  or silence of 30 seconds or more is `NONE`, even with a card pinned. Products outside the domain
  get `OUT_OF_DOMAIN`, and their utterances get no layer A span.
- **Flags**: `ASR_ERROR` when the span has an ASR error but its meaning is certain; `UNSURE` when
  you are not sure, saying why in `why`. Do not use `UNSURE` to avoid deciding.
- **why**: one Vietnamese sentence that names the cue and the rule, for example
  "Có con số và mốc thời gian (sau bảy ngày): R03." For skips, a note only when the reason is not
  obvious from the skip code.
- **refs**: guideline ids (`HD1.2`, `HD2.1` … `HD2.6`, and `HD2.4-B1`, `HD2.4-B2`, `HD2.4-B3` for the
  three steps), the rule id, and, when the legal basis matters to the decision, ids from this list:
  `ND342-D4`, `PL03-MP`, `LQC-D8`, `LQC-D19`, `LQC-D15a`, `LTMDT-D24`, `ND87-D50`, `ND87-D51`,
  `ND87-D70`, `VBHN55-D10`, `VBHN55-D16`.
- **findings**: only real gaps or contradictions in the guideline that you met in this batch.
