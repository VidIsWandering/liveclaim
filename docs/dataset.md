# ViLiveClaim

A Vietnamese dataset of skincare livestreams on TikTok Shop, with claims linked to products and risk labels grounded in the law. Collected and labeled for this project in October–December 2026.

## Scope

- **Products**: cosmetics for face and body skin (cleansers, makeup removers, toners, serums, moisturizers, sunscreens, masks, exfoliants, products for acne, melasma and aging, including products marketed as "cosmeceuticals"). Makeup, hair care, perfume, supplements and beauty devices are out of scope; segments presenting them are marked out of scope and get no claim labels.
- **Channel groups**: official brand stores, KOC/affiliate sellers, and small sellers. Each group talks and risks differently.
- **Screening**: candidate channels were verified through public endpoints (exists, goes live, viewable without logging in). Product ids from live-shopping events were resolved on public product pages, and a channel was kept only if at least 70% of its cart was in scope.

## Collection

162 sessions, 146.3 hours, recorded in October 2026; 140 sessions of 48 channels are usable. Per session: decoded room events (comments, pinned cards, product events, viewer counts), the 720p video stream, 16 kHz mono audio cut into utterances by Silero VAD (6–15 s), a keyframe every 5 s, and a low-resolution evidence video. Audio dropouts are filled with silence so audio, video and events share one timeline (ms since the session start).

Storage per session hour: FLAC audio 62.7 MB, evidence video 99.6 MB, keyframes 45.7 MB, compressed events 0.2 MB; 208.2 MB in all.

## Ethics

- Only public sessions, no login, no circumvention of access restrictions.
- Viewer identities are replaced with a salted hash on arrival, before anything is written; the salt lives only in the collector's secret configuration.
- Channels are referred to by codes (`CH01`, `CH02`, ...). The mapping to accounts is kept outside the repository.
- The dataset is shared for non-commercial research and education; users must not try to re-identify viewers. This repository holds the channel, session and utterance codes and set definitions (`dataset/`); the release itself is described in `dataset/RELEASE.md`.
- Labels are flags for people to review, not legal conclusions.

## Legal corpus and risk rules

`legal/` holds 13 source documents downloaded from the Official Gazette, each with a SHA-256 checksum and its validity dates in `legal/sources.json` (checked on 11/10/2026). Texts are extracted with Chapter, Section, Article, Clause and Point structure, keeping the amendment notes of consolidated texts, and split into 2,916 addressable chunks such as `nd-342-2025-ndcp:D4:K2` (Article 4, Clause 2 of Decree 342/2025). Superseded documents are recorded but never cited.

Every risk label carries a rule code; each rule names its cues and the provisions it was checked against verbatim:

| Rule | Cue | Level | Basis |
|---|---|---|---|
| R01 | Treating or preventing a disease or skin condition ("trị", "đặc trị", "khỏi", "dứt điểm") | Violation | Decree 342/2025 Art. 4(2); Decree 87/2026 Art. 70(4)(b); Circular 06/2011 Annex 03-MP |
| R02 | Changing the body's structure or physiology, permanent effects, reversing aging | Violation | Circular 06/2011 Annex 03-MP; Decree 342/2025 Art. 4(2) |
| R06b | Using the name, image or attire of doctors, pharmacists or medical facilities | Violation | Decree 342/2025 Art. 4(4); Decree 87/2026 Art. 70(3)(c) |
| R11 | An influencer says they have not used or do not understand the product yet still promotes it | Violation | Advertising Law Art. 15a(3)(a); Decree 87/2026 Art. 51(3) |
| R03 | Quantified effects, deadlines, "instantly", "completely" | Needs evidence | Advertising Law Art. 19(1); Decree 342/2025 Art. 4(2) |
| R04 | Superlatives and comparisons ("best", "number one", "only") | Needs evidence | Advertising Law Art. 8(10), 8(11); Decree 87/2026 Art. 50(2)(a) |
| R05 | Origin, authenticity, import | Needs evidence | Advertising Law Art. 8(9); E-commerce Law Art. 24(4) |
| R06a | Certifications, tests, awards, generic expert endorsement | Needs evidence | Advertising Law Art. 8(9), 19(1); E-commerce Law Art. 24(4) |
| R07 | Absolute safety, safe for everyone or for sensitive groups (pregnancy, children) | Needs evidence | Advertising Law Art. 19(1); E-commerce Law Art. 24(4) |
| R08 | A concrete reference price, a discount size, "cheapest" | Needs evidence | Advertising Law Art. 8(9), 8(11); E-commerce Law Art. 24(4); promotion regulations |
| R09 | Explicit time or quantity limits on an offer | Needs evidence | E-commerce Law Art. 24(4); promotion regulations |
| R10 | Refunds, returns, warranty, guaranteed results | Needs evidence | E-commerce Law Art. 24(4); Advertising Law Art. 8(9) |
| R12 | A specific effect beyond the basic function of the product type (whitening, fading dark spots, reducing acne, tightening pores) | Needs evidence | Decree 342/2025 Art. 4(2) |

The basic function follows the generic product type, not the listing name: cleansing for cleansers and removers, moisturizing and softening for creams, serums and masks, sun protection for sunscreens.

## Label layers

| Layer | Content | Used by |
|---|---|---|
| A. Claims | span in the utterance; one of six aspects; risk level (`VI_PHAM` violation, `CAN_CAN_CU` needs evidence, `KHONG_RUI_RO` no risk); rule code; product | T2, T3, T4 |
| B. Product segments | session catalog and the time ranges in which the seller presents each product; `X` codes for products outside the catalog | T3, T5 |
| C. Comments | intent (asks for information, wants to buy, doubts or complains, other) and the product mentioned | T5 |
| D. Reference transcripts | seller speech corrected by hand, names marked | T1 |

The six aspects follow Article 24(4) of the E-commerce Law: effect (`CONG_DUNG`), ingredients and safety (`THANH_PHAN_AN_TOAN`), origin and certification (`XUAT_XU_CHUNG_NHAN`), price (`GIA`), promotion (`KHUYEN_MAI`), warranty and returns (`BAO_HANH_DOI_TRA`). How to apply them is in [annotation-guideline.md](annotation-guideline.md).

## Labeling process

Labels are assigned per 10-minute window, chosen per channel and split to cover the three seller groups. Labeling transcripts come from PhoWhisper-large on a Kaggle GPU (13,501 utterances, 25.9 hours of speech).

Layers A and B go through four steps per window:

1. An LLM (Claude Sonnet) proposes labels following the guideline, with a reason for every span.
2. A stronger model (Claude Opus) audits each window independently against the keyframes and the whole-session transcript, and fixes, adds or drops spans.
3. Questions the guideline does not answer go to the author, whose answer becomes a new guideline version.
4. The author reviews the result on a review page: on train, every change made by the audit and a random 20% sample; on dev and test, everything.

On the random 20% train sample, no span out of 284 was found wrong (upper 95% bound on the error rate about 1.1%). The guideline was frozen at version 18 before the test set was labeled.

Layer C: retyped comments (same text within 2 minutes of a kept one) are stored as copies sharing one label. A sample of 3,000 comments from the labeled windows and the rest of the same sessions leaves 2,571 after removing comments TikTok resends on (re)connection. Train and dev proposals come from Claude Haiku; Claude Opus audits all of dev, a fixed 20% train sample and every train comment the proposer marked unsure; the author reviews all of dev and the 20% train sample. Test follows the dev process with Claude Sonnet proposing and is reviewed in full.

Layer D: 150 utterances (30 train, 120 test, 16 minutes of test audio) corrected by hand from the PhoWhisper transcript, with product, brand and ingredient names marked.

## Split by channel

All sessions of a channel belong to one split, and dev and test channels never appear in training. Dev and test each have two channels per seller group. Within train, 7 channels are held out as **val** for model selection.

| Split | Channels (official / KOC / small sellers) | Sessions | Hours | Labeled windows |
|---|---|---|---|---|
| Train | 36 (9 / 17 / 10) | 103 | 96.9 | 35 |
| Dev | 6 (2 / 2 / 2) | 17 | 17.0 | 12 |
| Test | 6 (2 / 2 / 2) | 20 | 19.9 | 12 |
| **Total** | **48** | **140** | **133.8** | **59** |

`dataset/split.json` and `dataset/windows.json` hold the split and the windows.

## Statistics

| | Train | Dev | Test | Total |
|---|---|---|---|---|
| Utterances in labeled windows | 2,896 | 1,033 | 927 | 4,856 |
| Claim spans (layer A) | 2,289 | 733 | 728 | 3,750 |
| of which `VI_PHAM` | 129 | 11 | 46 | 186 |
| Mean span length (syllables) | 10.3 | 12.1 | 10.7 | |
| Comments (layer C) | 1,667 | 344 | 560 | 2,571 |
| Utterances (layer D) | 30 | 0 | 120 | 150 |

Effect claims are about half of all spans, followed by price, promotion and ingredients; origin and warranty are rare (under 2%). "Needs evidence" is 50–59% of spans, mostly R12, then R08 and R09. Violations are rare: 6% on train and test, 2% on dev; R01 accounts for most of them.

## Consistency

A 10% sample was labeled again from scratch by the same process, with new model sessions that never saw the earlier labels and a review page that hid them: 2 of the 12 test windows (one per seller group, 150 utterances) for layers A and B, and 56 of 560 test comments for layer C. Intervals are 95% bootstrap intervals (2,000 resamples). Since both passes follow the same process, the numbers measure the repeatability of the labeling process, not agreement between independent annotators.

| Quantity | Agreement |
|---|---|
| Utterance: highest level (none, no risk, needs evidence, violation) | κ 0.92 [0.86, 0.97] |
| Utterance has a claim | κ 0.96 [0.91, 1.00] |
| Span F1, strict / partial | 0.66 / 0.91 |
| Aspect on overlapping spans (95) | κ 1.00 |
| Risk level on overlapping spans (95) | κ 0.92 [0.84, 0.98] |
| Product on overlapping spans | 90.5% |
| Layer B: same product over time (20 min) | 89.2% |
| Layer C: intent | κ 0.94 [0.83, 1.00] |
| Layer C: product | 82.1% |

## Availability

The release holds the labels of all four layers, the transcripts, the session catalogs, the audio of the labeled windows and the full Vietnamese annotation guideline; the per-session recordings are available on request. `dataset/RELEASE.md` describes each file and the terms of use.
