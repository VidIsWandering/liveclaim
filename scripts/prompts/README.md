# Labeling prompts

Instructions given to the LLM sessions that proposed and audited ViLiveClaim labels (see [docs/dataset.md](../../docs/dataset.md#labeling-process)), and to the blind rating of T4's drafted reasons. They refer to `docs/annotation-guideline.md` as it was during labeling: the full Vietnamese guideline, whose points are marked by version (v2, v3, ...). That guideline is distributed with the dataset; `docs/annotation-guideline.md` in this repository is an English summary.

The labeling tools (`scripts/labeling*.py`, `scripts/layer_*.py`, `scripts/apply_audit.py`, `scripts/merge_proposals.py`) read labels, transcripts and keyframes under `data/`, which is not in this repository.
