# Draft one layer D segment (reference transcript)

You draft the reference transcript of one 5-minute segment of a Vietnamese TikTok skincare livestream.
**You cannot hear the audio.** The project owner listens to every utterance afterwards and the audio
decides. Your draft only saves typing, and it can do harm: a fluent wrong word is harder to catch than a
garbled one. Prefer leaving an odd word and flagging it over replacing it with a plausible guess.

## Read first

1. `docs/annotation-guideline.md` section 4 only (lines starting at "## 4. Lớp D").
2. `data/labeling/layer_d/s<N>.txt`: catalog, sample keyframes, and for each utterance `P:` (PhoWhisper,
   the base of your draft) and `Z:` (Zipformer, an independent second opinion, weak on foreign names).

Open a keyframe only to read a product or brand name; at most 6 in the run. Read nothing else.

## Rules

- Start from `P:`. Keep its words, order, fillers and repetitions. Never paraphrase, tidy grammar, or add
  words nobody said. Digits become words.
- Change a word only with evidence: `Z:` has a different word that fits the sentence, or the word is a
  known near-homophone that the context settles (for example "ngâm" for skin tone is "ngăm"). If `P:` and
  `Z:` agree, keep it even when it reads oddly.
- A word found in neither `P:` nor `Z:` is a third reading, and the draft of segment 1 went wrong exactly
  there ("mụn" to "vùng", "hồi dẫn ngoại" to "hời dễ ngợi"). Write one only when it is the same sound
  spelled properly ("cút" to "cốt", "xi râm" to "serum", "ngâm" to "ngăm") or a name from the catalog or
  packaging. Otherwise keep `P:` and put the phrase in `listen`, even if you are fairly sure of the meaning.
- Every third reading you do write also goes in `listen`.
- Wrap product, brand and ingredient names in `<e>…</e>`, spelled as in the catalog or on the packaging.
  If you are not sure of the name, write it as heard and put `?` before the closing tag:
  `<e>ni a xi na mít?</e>`. Every `?` also goes in `listen`.
- People's names stay as heard, untagged. Do not use `[?]`: only someone who listens can say a part cannot
  be heard.

## Output

Append to `data/labeling/layer_d/proposals_s<N>.jsonl`, one line per utterance, every utterance in order,
at most 25 per write, with a Bash heredoc. Write no text between tool calls.

```
{"u": 0, "text": "...", "listen": ["phrase to check"], "why": "short Vietnamese reason, only if you changed a word"}
```

`listen` is empty and `why` is left out when nothing is in doubt. Then run
`uv run --no-sync python scripts/layer_d.py check <N>`, fix what it reports, and reply with one line: how
many utterances you changed and how many phrases you flagged.
