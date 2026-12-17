# LiveClaim

Real-time, product-grounded monitoring of advertising claims in Vietnamese skincare livestreams on TikTok Shop, built on a streaming big data platform.

Many livestreams run at the same time, each with audio, frames, comments and live-shopping events. For each stream, LiveClaim continuously:

1. transcribes the seller (ASR biased toward the session's product catalog);
2. extracts advertising claims: statements about a product's effect, ingredients and safety, origin and certification, price, promotion, or warranty and returns;
3. links each claim to a product in the session's catalog;
4. rates its legal risk (violation, needs evidence, no risk), cites provisions from a corpus of Vietnamese law, and attaches the evidence (audio clip, keyframe);
5. tallies viewer reactions per product (asks for information, wants to buy, doubts or complains);
6. alerts a human moderator while the stream is still live.

The system flags claims for a person to decide; it draws no legal conclusion. A moderator's decision becomes a precedent for later assessments.

The project also introduces **ViLiveClaim**, a Vietnamese dataset of skincare livestreams with product-linked claims and risk labels grounded in the law (see [docs/dataset.md](docs/dataset.md)).

## Architecture

```mermaid
flowchart LR
  C[Collector / replay] -->|lc.session, lc.utterance, lc.keyframe,<br/>lc.comment, lc.shopping, lc.room| K[(Kafka)]
  K --> Q0[Q0 ingest] --> L[(Delta Lake on HDFS)]
  K --> Q1[Q1 transcribe] -->|ASR service| K
  K --> Q23["Q23 per-session state<br/>T2 claims · T3 product · T5 viewers · alert rules"]
  Q23 -->|lc.claim, lc.verdict,<br/>lc.signal, lc.alert| K
  K --> A["Assessor (T4)<br/>Qdrant precedents · law corpus · LLM draft"] -->|lc.assessment| K
  K --> S[Sink] --> P[(PostgreSQL)] --> D[Dashboard]
  D -->|lc.review, lc.draft_request| K
  AF[Airflow] -.->|lake refresh, maintenance, health| L
```

- **Kafka** carries every event. Media stay on HDFS and messages carry only their paths (claim-check pattern).
- **Spark Structured Streaming 4.1** runs the queries in one application with the FAIR scheduler. **Q0** writes every topic to a Delta bronze table; **Q1** calls the ASR service (Zipformer on sherpa-onnx); **Q23** keeps per-session state with `applyInPandasWithState` and runs the claim extractor (ONNX int8, Embedded or Served), the product tracker (an HMM over the catalog and pinned cards), the viewer-intent classifier and the alert rules.
- **The assessor** is a separate service. For each alert it retrieves similar reviewed claims from Qdrant and quotes provisions from the legal corpus in `legal/`. On request, an LLM (Qwen3-VL-4B on llama.cpp) drafts a reason, shown as not reviewed.
- **The dashboard** (Streamlit) shows the alert queue with audio, frame, provisions and precedents, plus sessions, a timeline of claims and viewer signals, and system latency.
- **Airflow** schedules the lake refresh (silver, gold) and maintenance, and checks stack health. Streaming queries are long-running and are not Airflow tasks.

Details: [docs/architecture.md](docs/architecture.md), the five AI tasks in [docs/models.md](docs/models.md), results in [docs/evaluation.md](docs/evaluation.md).

## Results

Everything runs on one laptop (Intel i7-1355U, 32 GB RAM, inference on CPU only; Spark gets 4 cores).

**Models**, on the test set (six channels never seen in training):

| Task | Metric | Test |
|---|---|---|
| T1 ASR (Zipformer, beam, catalog hotwords) | WER on 120 hand-corrected utterances | 0.155 |
| T2 claim extraction | utterance has a claim, F1 | 0.79 |
| T2 risk level on gold spans | macro-F1 | 0.71 |
| T3 product of a claim, online | accuracy (catalog products) | 0.55 (0.60) |
| T4 deployed risk rule | macro-F1; violation precision / recall | 0.72; 0.87 / 0.59 |
| T4 citations from precedents | match the reviewed rule | 0.83 |
| T5 viewer intent | macro-F1 | 0.72 |

**System**, N recorded sessions replayed at real-time speed, 30 measured minutes per N:

| Concurrent streams | Claim latency p95 | Alert latency p95 | Kafka backlog at end |
|---|---|---|---|
| 1 | 4.7 s | 4.3 s | 0 |
| 8 | 7.9 s | 7.9 s | 0 |
| 16 | 11.8 s | 12.8 s | 0 |
| 8, with LLM drafts | 14.6 s | 16.2 s | 0 |

Repeated runs agree within half a second at 4 streams and above (claim p95 at 16 streams: 11.1–11.8 s). Writing the bronze lake costs about 4.4 s of that p95, more than any model on the alert path. Embedded and Served deployment of the same claim model give identical output and the same latency; Served halves the Spark worker's memory. Broker, worker and ASR failures lose no claim. See [docs/evaluation.md](docs/evaluation.md) for the full tables, ablations and a resource extrapolation to about 3,500 concurrent streams.

## Repository layout

| Path | What |
|---|---|
| `src/liveclaim/collector/` | TikTok LIVE recorder: audio, video, keyframes, comments, live-shopping events; no login |
| `src/liveclaim/replay/` | Stages recorded sessions on HDFS and replays N of them into Kafka at their original pace |
| `src/liveclaim/services/` | ASR, claim extractor (Served mode), assessor (T4), VLM, Kafka-to-PostgreSQL sink |
| `src/liveclaim/t2.py`, `t3.py`, `t5.py`, `alerts.py` | Model and rule logic that runs inside Spark |
| `src/liveclaim/dashboard/` | Moderator dashboard |
| `infra/` | Docker Compose stack, Spark apps, Airflow DAGs, PostgreSQL schema, Label Studio config |
| `legal/` | Law corpus: source registry with validity dates, extracted text by chapter, section and article |
| `dataset/` | Channel split, labeled-window registry and the description of the dataset release (`RELEASE.md`) |
| `scripts/` | Labeling tools, evaluations, benchmarks, Kaggle runners |
| `kaggle/` | Training and transcription kernels run on Kaggle GPUs |
| `docs/` | Architecture, models, dataset, annotation guideline, evaluation |
| `tests/` | pytest |

## Running it

Requirements: Docker and [uv](https://docs.astral.sh/uv/). Python 3.11 on the host; the Spark image uses Python 3.10. Host ports are in the 2xxxx range. Copy `.env.example` to `.env` and fill in the values.

The unit and integration tests need no data or model files; CI (`.github/workflows/ci.yml`) runs them with the linter on every push.

```bash
uv sync --all-groups
uv run pytest -q

# Stack: Kafka, HDFS, Spark, ASR, PostgreSQL, Qdrant, sink, assessor, dashboard (http://localhost:28501)
docker compose -f infra/docker-compose.yml --profile core --profile ai --profile serve up -d
uv run python -m liveclaim.replay.engine --topics-only
uv run python scripts/index_precedents.py

# Streaming queries first (they read from the latest offset), then a replay
docker exec liveclaim-spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
    --conf spark.scheduler.mode=FAIR --py-files /opt/liveclaim/apps/q0_ingest.py /opt/liveclaim/apps/pipeline.py q0 q1 q23
uv run python -m liveclaim.replay.stage <session dir> [...]
uv run python -m liveclaim.replay.engine <session dir> [...] --speed 1 --stagger 5

# Measured latency from the timestamps carried in the data
uv run python scripts/topic_latency.py lc.transcript transcribed_ms
```

Optional profiles add the LLM and VLM (`llm`), the claim extractor as a service (`served`), Airflow (`orchestrate`) and Label Studio (`label`). The benchmark behind the tables above is `scripts/benchmark_protocol.py`; the failure scenarios are in `scripts/failure_test.py`.

Model weights are not in the repository. The claim extractor, the intent classifier and the product matcher are trained with the kernels in `kaggle/` (runners in `scripts/kaggle_*.py`); the ASR and LLM models are public downloads listed in `docs/models.md`.

## Data and ethics

- Only public livestreams were recorded, without logging in.
- Viewer identities are replaced with a salted hash before anything is written to disk. The salt and any API keys live only in `.env`.
- Channels are referred to by codes (`CH01`, `CH02`, ...). Raw media, comments, transcripts and model weights are not in this repository, and raw media are not distributed.
- ViLiveClaim (labels of all four layers, transcripts, catalogs and the audio of the labeled windows) is shared for non-commercial research and education; the full session recordings are available on request. [dataset/RELEASE.md](dataset/RELEASE.md) describes the release and its terms; `scripts/export_dataset.py` builds it from the working data.

## License

Code and documentation are released under the [MIT License](LICENSE). The texts in `legal/` are extracted from Vietnamese legal documents published in the Official Gazette; `legal/sources.json` lists the source of each.
