# ViLiveClaim

ViLiveClaim is a Vietnamese dataset of skincare livestream commerce. It is built from recordings of public TikTok LIVE sessions with a TikTok Shop cart and has four layers of labels: advertising claims grounded in the session's products, with a legal risk level tied to the law; product segments; viewer comment intents; and hand-corrected transcripts. It was built for LiveClaim, a streaming system that flags risky advertising claims while a livestream is still on air.

## At a glance

| | |
|---|---|
| Recorded | 146 hours, October 2026, 162 session folders |
| Usable sessions | 140 sessions from 48 channels in three seller groups: official brand stores (`official`), affiliates and KOCs (`koc`), small sellers (`seller`) |
| Layer A: claims | 59 windows of 10 minutes, 4,856 utterances, 3,750 claim spans (aspect, risk level, rule, product) |
| Layer B: product segments | the same 59 windows |
| Layer C: comments | 2,571 comments (intent, product mentioned) |
| Layer D: corrected transcripts | 150 utterances |

Channels are coded `CH01`, `CH02`, ...; products inside a session are coded `P01`, `P02`, ... in that session's catalog.

## Splits

Splits are by channel, so the test channels never appear in training or model selection.

| Split | Channels | Sessions | Hours | Labeled windows |
|---|---|---|---|---|
| train | 36 | 103 | 96.9 | 35 |
| dev | 6 | 17 | 17.0 | 12 |
| test | 6 | 20 | 19.9 | 12 |

`split.json` lists every channel with its group, sessions and split; `windows.json` records how the labeled windows were sampled; `layer_d_segments.json` records the layer D sample.

## Files

| Path | Content |
|---|---|
| `layer_ab.jsonl` | One line per labeled window: `split`, `window`, `labels` (layers A and B) |
| `layer_c.jsonl` | One line per labeled comment (layer C) |
| `layer_d.jsonl` | One line per hand-corrected utterance (layer D) |
| `transcripts/<session>.jsonl` | PhoWhisper-large transcript of each session: `utterance_id`, `part`, `start_ms`, `end_ms`, `text` |
| `catalogs/<session>.json` | Product catalog of each session from the shopping events: `code`, `product_id`, `name`, `shop_name`, `categories`, `domain_class`, `price`, `first_seen_ms`, pinning (`pinned`, `pinned_ms`), `keyframe` |
| `window_audio/<window_id>.m4a` | Audio of each labeled window |
| `guideline/annotation-guideline.md` | The full annotation guideline (Vietnamese), with the risk rules and their legal bases |

### `layer_ab.jsonl`

`window` holds what the annotators saw: `window_id`, `session_id`, `group`, `window_start_ms` (offset in the session), `catalog_text`, `pins` (pinned product cards as `[start, end, product]`, times `mm:ss` from the window start) and `utterances` (`utterance_id`, `time`, `start`, `end` in seconds from the window start, `text`).

`labels` holds:

- `spans`: one object per claim.
  - `u`: index of the utterance in `window.utterances`.
  - `text`: the claim, an exact substring of that utterance's text. `nth` (optional) picks a later occurrence of the same substring.
  - `aspect`: `CONG_DUNG` (effects), `THANH_PHAN_AN_TOAN` (ingredients and safety), `XUAT_XU_CHUNG_NHAN` (origin and certification), `GIA` (price), `KHUYEN_MAI` (promotion), `BAO_HANH_DOI_TRA` (warranty and returns). These are the six aspects of Article 24(4) of the Law on E-commerce 122/2025/QH15.
  - `risk`: `VI_PHAM` (violation), `CAN_CAN_CU` (needs evidence), `KHONG_RUI_RO` (no risk).
  - `rules`: risk rules `R01`–`R12` (with `R06a`, `R06b`); each rule cites provisions checked against the original legal texts.
  - `product`: a catalog code, `X01`... for a product presented but not in the cart, `MULTI`, or `UNKNOWN`.
  - `flags`: `ASR_ERROR` (transcription errors, meaning still clear), `UNSURE`.
  - `why`: the annotator's reason, in Vietnamese.
  - `refs`: the guideline sections applied.
- `segments`: layer B, `[start, end, product, note]` with times `mm:ss` from the window start.
- `skips`: utterances without a claim, by index (or range), with a reason code such as `KEU_GOI` (calls to buy), `THAO_TAC` (live operations), `CACH_DUNG` (usage), `MO_TA` (description), `KHONG_RO` (unreadable), `AO_GIAC` (ASR hallucination). `skip_notes` explains some of them.

### `layer_c.jsonl`

`id` (`<session>:<index>`), `session_id`, `channel`, `group`, `split`, `t_ms` (time in the session), `text`, `copies` (identical comments collapsed into this one), `intent`, `product`, `unsure`, `label_source`.

Intents: `HOI_THONG_TIN` (asks for information), `Y_DINH_MUA` (wants to buy), `NGHI_NGO_PHAN_ANH` (doubts or complains), `KHAC` (other).

`label_source` says how the label was made: `owner_reviewed` (all dev and test comments, and a train sample), `llm_audited` or `llm_proposed` (the rest of train).

### `layer_d.jsonl`

`utterance_id`, `session_id`, `split`, `text`. In `text`, `<e>…</e>` marks a name (product, brand, ingredient); a name ending in `?` was written as heard; `[?]` marks words that could not be made out.

### Session media (on request)

As is usual for data collected from social platforms, the recordings themselves are not redistributed in this release: only the audio of the 59 labeled windows is included, so the labels can be checked against what was said. The per-session archive (162 sessions, about 38 GB) is available for non-commercial research on request to the author. Each session folder holds:

| File | Content |
|---|---|
| `audio_NN.m4a` | Original audio |
| `audio16k_NN.flac` | Audio at 16 kHz mono |
| `evidence_NN.mp4` | Low-rate video kept as evidence |
| `keyframes/`, `keyframes.jsonl` | Keyframes and their times |
| `utterances.jsonl` | Voice activity segments |
| `events.jsonl.gz` | TikTok LIVE events as received: comments, likes, shopping and pinned-product events. Viewer identifiers are replaced by salted hashes at capture; phone numbers in comments are masked |
| `manifest.json`, `recording.json`, `room.json`, `screening.json`, `processed.json` | Session metadata, recording parameters, product-scope screening and post-processing records |

## How the labels were made

Transcripts for labeling come from PhoWhisper-large. For layers A and B, an LLM proposed labels with reasons following a versioned guideline, a stronger LLM audited every proposal against the keyframes and the whole-session transcript, questions about the guideline were decided by the author, and the author reviewed every dev and test label. A 10% re-label gives Cohen's κ 0.92 on the highest risk level of an utterance, span F1 0.91 (partial) and 0.66 (strict), 89.2% agreement on product segments and κ 0.94 on comment intent.

## Terms of use

- The sessions were public livestreams, recorded without logging in. Rights to the recordings remain with their owners; the window audio in this release, and any media provided on request, are for non-commercial research and education only.
- The annotations (labels, transcripts, catalogs, registries) are released under CC BY-NC 4.0.
- Do not try to re-identify viewers.
- Risk labels are flags for human review under the guideline, not legal findings about any seller.

## Citation

Nguyễn Quốc Bảo. *LiveClaim: Real-Time Product-Grounded Advertising Claim Monitoring for Vietnamese Skincare Livestream Commerce on a Streaming Big Data Platform*, and the ViLiveClaim dataset. 2026.
