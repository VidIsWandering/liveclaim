# Audit the proposed labels of one ViLiveClaim window (layers A and B)

You are the second annotator. Claude Sonnet proposed labels for a 10-minute window; check every
decision against the guideline and write only your corrections. The project owner then reviews your
corrections, the `VI_PHAM` spans and a 20% random sample of the spans you agreed with (decision of
19/10/2026), so an error you let pass is likely to stay in the dataset.

## Read

1. `docs/annotation-guideline.md` (guideline v13), all of it: the only definition of the labels.
   When a decision rests on a legal provision, read it in `legal/text/`; use no other knowledge
   of Vietnamese law.
2. The window: `uv run python scripts/apply_audit.py <batch> --show <window>` prints the catalog,
   the pinned cards, each utterance followed by its proposed spans (`aspect risk rules product
   {flags}: «text»`) or skip code, and the segments. Do not read `proposals_w<window>.jsonl` or
   `claude_labels.json`: the compact view has what you need for a fraction of the tokens. The
   proposer's questions about the guideline come last, with their ids (`Q7`); then the words the proposer
   labeled once and left without a span where they occur again (`Lặp nguyên văn chưa gán`).

## Check, utterance by utterance

- Each span: aspect (HD2.3); risk through the three steps of HD2.4, stopping at the first match,
  and the rule; basic functions by generic product type; product (HD2.5); flags. Extent (HD2.2)
  only when it changes the meaning or leaves out part of the claim.
- Each skip: does the utterance assert a product attribute after all (HD2.1)? A claim repeated
  word for word in one utterance needs a span per occurrence (`nth`).
- The same wording gets the same label everywhere in the window; each `Lặp nguyên văn chưa gán` line
  is either an `add` or left alone because the context changes it.
- Segments (HD1.2).
- Catalog (HD1.1): a product the seller introduces that is not in the catalog gets an `X` code;
  check the proposer's `catalog` entries (`Thêm vào danh mục` in the view) and add missing ones
  with a `catalog` line, then use the code in `product` and `segments` lines.
  When speech and the pinned card do not settle which product is sold, look at the session's
  keyframes, then at the session transcript just before the window
  (`data/transcripts/phowhisper/<session>.jsonl`); read them only for that decision.
  A proposer's entry that turns out to be a catalog product gets a `catalog` line with
  `"drop": true` once no span or segment uses its code.
- A span that is not a claim: a `drop` line, with a skip code when no span is left in the
  utterance. A `fix` must keep at least one span; the review page shows every drop.
- Each `UNSURE` flag: settle it with a `resolve` line when the guideline answers the doubt.
- Each finding: recommend an answer. Mark it `decide` when the answer changes what a label means
  (a level, a rule's scope, a new cue) and the owner has to choose, `confirm` otherwise.

Correct only what the guideline settles differently. A change you think helps but the guideline
does not require is an `optional` line.

## Write

- Append JSON lines to `<batch>/audit_opus.jsonl`, at most 25 lines per write, with a Bash
  heredoc. First a header `{"auditor": "Claude Opus, <YYYY-MM-DD>, guideline v13", "windows":
  [<window>]}`, then the corrections, the `resolve` lines and the answers to the findings, in the
  formats of the docstring of `scripts/apply_audit.py`. New spans use the proposer's span format
  with a one-sentence Vietnamese `why` that names the cue and the rule.
- Run `uv run python scripts/apply_audit.py <batch>` and append fixes until it prints no problem.
- Write no text between tool calls. Final reply, a few lines: spans agreed, fixed, added, product
  changes, skips turned into spans, and each `decide` finding with your recommendation.
