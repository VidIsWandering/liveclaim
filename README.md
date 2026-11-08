# LiveClaim

Real-time, product-grounded monitoring of advertising claims in Vietnamese skincare livestreams on TikTok Shop, on a streaming big data platform.

Many livestreams run at the same time, each with audio, frames, comments and live-shopping events. For each one, LiveClaim continuously:

1. transcribes the seller (ASR biased toward the session's product catalog);
2. extracts advertising claims, meaning statements about a product's effect, ingredients and safety, origin and certification, price, promotion, or warranty and returns;
3. links each claim to a product in the session's catalog;
4. rates its legal risk (violation, needs evidence, no risk), cites the provisions from a corpus of Vietnamese law, and attaches the evidence (audio clip, keyframe);
5. tallies viewer reactions per product (asks, wants to buy, doubts or complains);
6. alerts a human moderator while the stream is still live.

The system flags claims for a person to decide. It draws no legal conclusion. A moderator's decision becomes a precedent for later assessments.

The project also builds **ViLiveClaim**, a Vietnamese dataset that was collected and labeled for this work. The raw media and comments are not in this repository; see [Data and ethics](#data-and-ethics).

## Architecture

```mermaid
flowchart LR
  C[Collector / replay] -->|lc.session, lc.utterance, lc.keyframe,<br/>lc.comment, lc.shopping| K[(Kafka)]
  K --> Q0[Q0 ingest] --> L[(Delta Lake on HDFS)]
  K --> Q1[Q1 transcribe] -->|ASR service| K
  K --> Q23["Q23 per-session state<br/>T2 claims · T3 product · T5 viewers · alert rules"]
  Q23 -->|lc.claim, lc.verdict,<br/>lc.signal, lc.alert| K
  K --> A["Assessor (T4)<br/>Qdrant precedents · law corpus · LLM draft"] -->|lc.assessment| K
  K --> S[Sink] --> P[(PostgreSQL)] --> D[Dashboard]
  D -->|lc.review| K
  AF[Airflow] -.->|lake refresh, maintenance, health| L
```

The data flows through these components:

- **Kafka** carries every event. Media stay on HDFS and messages carry only their paths (claim-check pattern).
- **Spark Structured Streaming 4.1** runs the queries in a single application that uses the FAIR scheduler:
  - **Q0** writes every topic to a Delta bronze table on HDFS.
  - **Q1** calls the ASR service (Zipformer, sherpa-onnx).
  - **Q23** keeps per-session state with `applyInPandasWithState`. It holds:
    - the claim extractor (XLM-R int8, ONNX, Embedded or Served);
    - the product tracker (an HMM over the catalog, with pinned cards);
    - the viewer signals;
    - the alert rules.
- **The assessor** is a separate service. For each alert it retrieves similar reviewed claims from Qdrant and quotes provisions from the legal corpus in `legal/`. An LLM (Qwen3-VL-4B on llama.cpp) then drafts a reason; the draft is clearly marked as not reviewed and arrives later through a queue of its own.
- **The dashboard** (Streamlit) shows the alert queue with audio, frame, provisions and precedents. It also shows sessions, a timeline of claims and viewer signals, and system latency.
- **Airflow** schedules lake refresh and maintenance and checks stack health. Streaming queries are long-running and are not Airflow tasks.

Design notes, measurements and decisions are in `docs/` (in Vietnamese): architecture in `docs/04-he-thong.md`, AI tasks in `docs/03-ai.md`, evaluation in `docs/05-danh-gia.md`, and the decision log in `docs/quyet-dinh.md`.

## Results so far

All on one laptop: an i7-1355U (10 cores, 15 W TDP), 32 GB RAM, CPU inference only. Spark has 4 cores. N recorded sessions were replayed at real-time speed, with 5 minutes of warm-up and 30 measured minutes per N (`docs/05-danh-gia.md` §2).

| Concurrent streams | Claim latency p95 | Alert latency p95 | Kafka backlog at end |
|---|---|---|---|
| 1 | 4.8 s | 4.2 s | 0 |
| 8 | 7.5 s | 6.8 s | 0 |
| 16 | 11.6 s | 11.9 s | 0 |
| 8, with LLM drafts | 14.6 s | 16.2 s (legal basis 16.5 s) | 0 |

The targets were a claim p95 of 20 s or less and an alert with its legal basis within 120 s. Without the LLM, all 16 streams meet them. That is the most the laptop measurement went up to, so it is not a limit of the system.

Further results are in `docs/05-danh-gia.md`:
- Embedded versus Served for the same model gives identical output and similar latency; the difference is in memory.
- Failure scenarios: a broker down, a Spark worker down, the ASR service restarting.
- An extrapolation to about 3,500 concurrent streams.

## Repository layout

| Path | What |
|---|---|
| `src/liveclaim/collector/` | TikTok LIVE recorder: audio, video, keyframes, comments, live-shopping events; no login |
| `src/liveclaim/replay/` | Stages recorded sessions on HDFS and replays N of them into Kafka at their original pace |
| `src/liveclaim/services/` | ASR, claim extractor (Served mode), assessor (T4), Kafka-to-PostgreSQL sink |
| `src/liveclaim/t2.py`, `t3.py`, `t5.py`, `alerts.py` | Model and rule logic that runs inside Spark |
| `src/liveclaim/dashboard/` | Moderator dashboard |
| `infra/` | Docker Compose stack, Spark apps, Airflow DAGs, PostgreSQL schema |
| `legal/` | Law corpus: source registry with validity, extracted text by chapter, section and article |
| `dataset/` | Channel split and labeled-window registry (no raw data) |
| `scripts/` | Labeling tools, evaluations, benchmarks, Kaggle training |
| `docs/` | Design notes |
| `tests/` | pytest |

## Running it

Requirements: Docker and [uv](https://docs.astral.sh/uv/). Python is 3.11 and the Spark image uses Python 3.10. Ports are in the 2xxxx range.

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
```

Optional profiles add the LLM (`llm`), the claim extractor as a service (`served`), Airflow (`orchestrate`) and Label Studio (`label`). The benchmark that produced the table above is `scripts/benchmark_protocol.py`.

## Data and ethics

- Only public livestreams were recorded, without logging in.
- Commenters are anonymized with a salted hash. The salt and any API keys live only in `.env`.
- Raw media, comments, transcripts and model weights are not committed, and raw media are not distributed.

## Status

Work in progress until January 2027:
- **Done:** the training-set labels; the streaming pipeline with claim extraction, product linking, viewer signals, legal assessment and the dashboard; the system benchmark.
- **In progress:** review of the dev set; hand-labeling of the test set (from channels never seen in training); the comment intent model; the English report.
