# Models

LiveClaim follows a cascade: every utterance goes through cheap steps (ASR, a small encoder, rules, a precedent lookup); the LLM is called only when a moderator asks for a drafted reason. All inference runs on CPU. Training runs on free Kaggle GPUs with the kernels in `kaggle/`.

## T1: catalog-biased ASR

- **Model**: Vietnamese Zipformer transducer trained on about 70,000 hours, ONNX int8 through sherpa-onnx (`sherpa-onnx-zipformer-vi-int8-2025-04-20`); a 30M-parameter model (`sherpa-onnx-zipformer-vi-30M-int8-2026-02-09`) is kept for comparison.
- **Service**: FastAPI (`src/liveclaim/services/asr.py`) that reads clips from HDFS and decodes with beam search on a bounded thread pool. One recognizer serves every session.
- **Hotwords per stream**: product and brand names from the session catalog are set on each decoding stream (score 3.0), so one shared recognizer serves sessions with different catalogs without state leaking between them.
- **Cost**: real-time factor 0.035–0.047 on one CPU thread.
- PhoWhisper-large, run on Kaggle (`kaggle/phowhisper/`), produces the transcripts used for labeling.

## T2: claim extraction

- **Architecture**: a Transformer encoder with two heads: BIO tagging over the six aspects (13 tags) and a three-way risk classifier over the span representation; the loss is the sum. Fragments of the same aspect up to 4 words apart are merged and one-word fragments dropped after inference.
- **Choice**: XLM-R base beat ViSoBERT and PhoBERT on the validation channels. Two utterances of left context did not help beyond seed variance, so the deployed model reads one utterance at a time.
- **Deployment**: ONNX int8, one utterance per call (batching changed int8 activations and therefore outputs). It runs **Embedded** inside the Spark Python workers or **Served** as a FastAPI service (`src/liveclaim/services/claims.py`, profile `served`); both give identical output.

## T3: linking claims to products

- **Model**: an online HMM kept in the per-session state of Q23 (`src/liveclaim/t3.py`). Hidden state: the product being presented (catalog products plus NONE). Sticky transitions. Emissions combine, log-linearly, the pinned product card at the time of speech, name matching in the transcript, image similarity and, when available, a VLM answer. Weights are grid-searched on train windows.
- **Findings**: the pinned card carries most of the signal. Name matching gets weight 0 (listing names are long marketing strings, sellers say something else, and ASR breaks foreign names). A fine-tuned multilingual-E5-small matcher and SigLIP2 image similarity were evaluated and not deployed, as neither improved over the card.
- **VLM when unsure**: when the tracker's belief is low on an utterance with a claim and no pinned card, Q23 sends a rate-limited request on `lc.vision_request`; Qwen3-VL-4B reads the keyframe and answers on `lc.vision`. It rarely beats the tracker on catalog products but recognizes about a third of the products outside the catalog.
- **Checking the pinned card with the VLM** (`scripts/t3_pin_check.py bound`): a simulated VLM that is always right, asked every 2 minutes at a claim with a pinned card, makes the tracker drop a card it contradicts until the card changes. With the answer 60 s late, as a CPU VLM gives it, dev falls from 0.675 to 0.606 and test rises only from 0.548 to 0.575: the seller has moved on by then. With instant answers, test reaches 0.644 (every 2 minutes) or 0.720 (every 30 s). The real Qwen3-VL-4B, asked at the same points on train, val and dev (259 calls, two prompts), contradicts a correct pinned card about half the time and names the right product for a wrong card in 6–28% of cases; accuracy falls on every fold even with instant answers (dev 0.675 to 0.38). The check is not deployed and test was not scored for it: it needs both a fast VLM and a much better product recognizer, such as crops of the seller's hands matched against catalog images.

## T4: risk assessment with citations

- **Retrieval**: law text and sales talk share almost no words (BM25 finds the right article in the top 5 for 5.8% of claims). Reviewed **precedents** work instead: claims are embedded with multilingual-e5-small (ONNX) and searched in Qdrant; for 99.6% of validation claims a precedent with the same rule is in the top 5.
- **Risk level**: the higher of T2's level and a vote over the 7 nearest precedents, with a violation kept only when the precedent vote agrees. The 4B LLM judging alone was clearly worse and slow on CPU, so it does not decide the level or choose provisions.
- **Citations**: the provisions follow the rules of the precedents and are quoted verbatim from `legal/`. A precedent with cosine 0.92 or more is reused directly with its reviewed reason.
- **LLM draft**: on request from the dashboard (`lc.draft_request`), Qwen3-VL-4B (GGUF Q4_K_M on llama.cpp) writes one sentence of reasoning, shown as not reviewed. The law sits in a fixed prompt prefix so llama.cpp caches it. Prompt v2 adds a guide per risk level and an output check that removes legal conclusions.
- **Feedback**: a moderator's confirm or dismiss returns on `lc.review` and becomes a precedent. Only people create precedents.

## T5: viewer signals

- **Intent**: four classes (asks for information, wants to buy, doubts or complains, other). A ViSoBERT classifier fine-tuned on the comment alone (selected by the mean over seeds), ONNX int8 inside Q23, with the complaint label of a keyword and teencode rule set kept because the rules are precise on that rare class.
- **Product**: the product T3 is tracking at the time of the comment.
- **Alert**: AUDIENCE fires at 5 or more doubtful or complaining comments about one product within 5 minutes.

## Public models used

| Use | Model |
|---|---|
| ASR | sherpa-onnx Zipformer Vietnamese (70k hours, int8; 30M int8 for comparison) |
| Labeling transcripts | PhoWhisper-large |
| T2 encoder | XLM-RoBERTa base (fine-tuned) |
| T5 encoder | ViSoBERT (fine-tuned) |
| Precedent embeddings | multilingual-e5-small |
| LLM and VLM | Qwen3-VL-4B-Instruct, GGUF Q4_K_M with its vision projector |
| Image similarity (evaluated) | SigLIP2 |
