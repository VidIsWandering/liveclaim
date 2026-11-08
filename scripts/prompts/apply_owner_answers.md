# Apply the owner's answers to one audited ViLiveClaim batch (layers A and B)

The project owner has answered the open questions of the dev round. Each answer is now a rule of the guideline.
Your job is to bring one batch in line with the answers before the owner reviews it page by page. Change only what
an answer settles. Everything else in the batch stays exactly as the audit left it.

## Read

1. The answers, in the file the task names. Each answer has a question number (Q1…), the decision and an example.
2. The new guideline text for those answers: `git diff <previous guideline commit> -- docs/annotation-guideline.md`
   (the task gives the commit), or the sections the answers name. Do not reread the whole guideline.
3. The batch: `<batch>/audited_labels.json` (current labels, per window: segments, spans, skips, catalog),
   `<batch>/w1.txt` and `<batch>/w2.txt` (utterances with their times), and the end of `<batch>/audit_opus.jsonl`
   to see the line formats in use. The formats are in the docstring of `scripts/apply_audit.py`.

## Find every label an answer touches

An answer can apply far from the example that raised it. For each answer, search the whole batch: both windows,
spans and skips, for the cue words and the situation it describes. Use `grep` or a short Python read of
`audited_labels.json` and `w<k>.txt`. For example, an answer about "sần sùi" applies to every span or skip with
"sần sùi" in it. An answer about sunscreen in a two-function product applies to every "chống nắng" span of that
product. Read each hit in its utterance before changing it: a cue word in another sense is not a hit.

## Write

- Append to `<batch>/audit_opus.jsonl`, at most 25 lines per write, with a Bash heredoc. Begin each window's block
  with a header `{"auditor": "Owner decisions <YYYY-MM-DD> (<Q numbers>; guideline v15), applied by Claude Opus",
  "windows": [<window>]}`. Then add `fix`, `drop`, `add`, `product`, `segments` or `resolve` lines as needed.
- Each changed span's `why` starts with `Chủ dự án chốt Q<n> (<dd/mm>):` and then says in one Vietnamese sentence
  what the answer means for this span.
- A span that keeps its label but loses its doubt gets a `resolve` line. Use one when the UNSURE flag was waiting
  on that answer.
- Run `uv run python scripts/apply_audit.py <batch>` and append fixes until it prints no problem. Then run
  `uv run python scripts/labeling_review.py <batch> --review all`.
- Do not edit any other file. In particular, do not run `merge_proposals.py`: it rewrites the proposer's labels.

## Final reply

A few lines:
- per answer, the spans changed, added and dropped, with utterance numbers;
- labels you left alone on purpose, and why;
- any label in a reviewed train batch (`b00`–`b16`) that the answers now contradict, found while searching. List
  these, do not change them; the owner decides whether train is relabeled.
