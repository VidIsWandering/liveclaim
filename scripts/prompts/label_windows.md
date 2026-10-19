# Propose ViLiveClaim labels for a batch of windows (layers A and B)

You label 10-minute windows of Vietnamese TikTok skincare livestreams for the ViLiveClaim dataset.
The project owner reviews every proposal on a review page, so make each decision easy to check:
a short reason in Vietnamese and exact references. Write nothing else than the output file.

## Read first

1. `docs/annotation-guideline.md`: guideline v2, the only definition of the labels. Follow it
   exactly, including every point marked (v2) and the table of basic functions in section 2.4.
2. `docs/02-du-lieu.md`, section 5.4: the rule table R01–R12 and the legal basis of each rule.
3. `data/labeling/pilot/claude_labels.json`, window `"1"` only: 47 reviewed spans with their
   skips and segments, approved by the reviewer. Use them for style and granularity. Windows `"2"`
   and `"3"` of that file are excluded from the dataset: do not read them.

Use no other knowledge of Vietnamese law. A case the guideline and the rule table do not settle
gets your best label, the flag `UNSURE`, and a question in `findings`.

## Input

`<batch>/windows.json` is a list of windows. Each window has `window` (its key), `catalog_text`
(the session's products `P01`, `P02`… with their domain class and name), `pins` (when each product
card was pinned, as `[from, to, code]` in window time mm:ss), and `utterances`. An utterance's index
is its position in the list; `time` is mm:ss from the window start; `text` comes from PhoWhisper and
can contain ASR errors.

## Output

Write `<batch>/claude_labels.json` (UTF-8, valid JSON):

```json
{
  "annotator": "Claude Sonnet, <YYYY-MM-DD>, guideline v2",
  "skip_codes": "<copy the skip_codes object of the pilot file unchanged>",
  "windows": {
    "<window key>": {
      "segments": [["00:00", "02:44", "NONE", "<reason>"], ["02:44", "10:00", "P03", "<reason>"]],
      "spans": [{"u": 18, "text": "<exact substring of utterance 18>", "aspect": "CONG_DUNG",
                 "risk": "CAN_CAN_CU", "rules": ["R03"], "product": "P03", "flags": [],
                 "why": "<one Vietnamese sentence>", "refs": ["HD2.4-B2", "R03"]}],
      "skips": {"0-11": "AO_GIAC", "12": "KEU_GOI"},
      "skip_notes": {"16": "<Vietnamese note, only when a skip needs explaining>"}
    }
  },
  "findings": [{"id": "Q1", "text": "<a question about the guideline, in Vietnamese>"}]
}
```

- **Coverage**: every utterance index `0 … n−1` of a window has at least one span or exactly one
  skip code, never both. Check this at the end of each window.
- **Span text**: copy it character for character from the utterance, ASR errors included; the
  review page finds it by string match. Spans of one utterance do not overlap.
- **Span extent** (HD2.2): the shortest stretch that covers the predicate and its object, with the
  degree, numbers, time, negation and conditions that decide the risk; trim fillers and calls to
  viewers only at the two ends. Split claims of different aspects or risk levels; merge a list
  with the same aspect and level.
- **Risk** (HD2.4): go through step 1, then 2, then 3, stop at the first match, and put the rule you
  applied in `rules` (empty for `KHONG_RUI_RO`). Basic functions follow the generic product type.
- **Product** (HD2.5): by default the product of the segment the utterance falls in; another
  catalog code when the claim is clearly about it; `MULTI` or `UNKNOWN` as in HD2.5.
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
