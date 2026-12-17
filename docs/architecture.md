# Architecture

## Data flow

```
Replay engine (recorded sessions; a live collector publishes the same messages)
   │  lc.session, lc.utterance, lc.keyframe, lc.comment, lc.shopping, lc.room   (media on HDFS, paths in messages)
   ▼
Kafka ──► Q0 ingest ──► Delta bronze on HDFS ──► silver / gold (batch, Airflow)
   │
   ├──► Q1 transcribe ──(ASR service)──► lc.transcript
   │
   └──► Q23 per-session state: T2 claims, T3 product, T5 viewer intent, alert rules
            ──► lc.claim, lc.verdict, lc.signal, lc.alert, lc.vision_request
                    │
                    ├──► assessor (T4): precedents in Qdrant, provisions from legal/ ──► lc.assessment
                    │        └── LLM draft on lc.draft_request
                    ├──► VLM service ──► lc.vision ──► back into Q23
                    └──► sink ──► PostgreSQL ──► dashboard ──► lc.review, lc.draft_request
```

Principles (code comments refer to them by number):

1. **Claim check.** Media (audio clips, keyframes) live on HDFS; Kafka carries only metadata and paths. Messages stay small, and the services that read media keep no state, so they scale out.
2. **Partition by session.** Every topic is keyed by the session id, which keeps events of a session in order and brings a session's state to one place.
3. **Live and replay look the same.** The replay turns a recorded session into the messages a live collector would publish, at the original pace (x1, x2, x4) and for N sessions in parallel. Development and benchmarks run on replay.
4. **Idempotent writes.** Claim and alert ids are derived from content (the utterance id, span position and aspect), and every sink upserts by id, so a rerun or a recovery from a checkpoint creates no duplicates. Inference handles one utterance per call so that a replay produces the same ids.
5. **A fast path apart from the storage path.** Alerts go Kafka → PostgreSQL → dashboard with low latency; Delta Lake is written in larger batches to avoid many small files and commits.
6. **Latency from timestamps in the data.** Input messages carry the time they entered Kafka (`emitted_ms`), every derived record the time it was made (`transcribed_ms`, ...); latency is the difference (`scripts/topic_latency.py`), not a reading from logs.

People decide: the LLM only drafts, the level comes from T2 and precedents, and precedents come only from moderators' decisions.

## Kafka topics

| Topic | Producer | Content |
|---|---|---|
| `lc.session` | collector / replay | session start and end, catalog |
| `lc.utterance` | collector / replay | VAD utterance with its audio path on HDFS |
| `lc.keyframe` | collector / replay | keyframe path, every 5 s |
| `lc.comment` | collector / replay | anonymized comment |
| `lc.shopping` | collector / replay | pinned product cards, product events |
| `lc.room` | collector / replay | viewer counts and room events |
| `lc.transcript` | Q1 | ASR text |
| `lc.claim`, `lc.verdict` | Q23 | claims with aspect, product and level |
| `lc.signal` | Q23 | comment intent and product |
| `lc.alert` | Q23 | alerts (HIGH, AUDIENCE, ...) |
| `lc.vision_request`, `lc.vision` | Q23, VLM service | VLM product question and answer |
| `lc.assessment` | assessor | legal basis, precedents, later the LLM draft |
| `lc.draft_request`, `lc.review` | dashboard | draft requests, moderator decisions |

Partitions are keyed by session (16 partitions), so ordering holds within a session.

## Spark application

One Spark Structured Streaming 4.1 application (Delta Lake 4) with the FAIR scheduler runs three queries:

- **Q0** appends every topic to one bronze Delta table, one commit per micro-batch; the transaction app id carries the streaming query id, so restarts are idempotent.
- **Q1** batches utterances to the ASR service.
- **Q23** is one stateful query for claims, products, viewer signals and alerts. Fusing what were two stateful queries, and lowering the Kafka fetch wait to 20 ms, took claim p95 at 16 streams from 34.3 s to 14.8 s with identical output.

Batch jobs (`infra/spark/apps/lake_batch.py`) merge silver tables by id and rebuild gold aggregates; Airflow schedules them (`infra/airflow/dags/`).

## Storage

| Store | Holds | Why |
|---|---|---|
| HDFS + Delta Lake | media, bronze/silver/gold tables | the retention requirement for livestream recordings needs a data lake, not only a database |
| PostgreSQL | sessions, claims, alerts, assessments, signals | the dashboard's queries |
| Qdrant | precedent embeddings | nearest reviewed claims for T4 |

## Services and profiles

`infra/docker-compose.yml` defines the stack by profile:

| Profile | Services |
|---|---|
| `core` | Kafka (KRaft), HDFS namenode and datanode, Spark master and worker |
| `ai` | ASR |
| `serve` | PostgreSQL, Qdrant, sink, assessor, dashboard (port 28501) |
| `served` | T2 claim extractor as a service |
| `llm` | llama.cpp LLM, VLM service |
| `orchestrate` | Airflow |
| `label` | Label Studio |

`infra/docker-compose.cluster.yml` overrides the topology for failure tests: three brokers with replication 3 and two Spark workers.

## Embedded and Served

The same T2 model runs Embedded (inside each Spark Python worker) or Served (a separate FastAPI service called from Q23). Output is identical (372/372 claims); latency is the same under the full protocol (claim p95 at 16 streams 11.8 s against 11.9 s); Embedded loads one copy per Spark Python worker (the 4-core worker peaks at 5.0 GiB against 2.8 GiB), Served keeps one 0.67 GiB copy. Embedded needs no extra service but a model change restarts the query; Served can be updated on its own and moved to a GPU.

## Collection

`src/liveclaim/collector/` records public TikTok LIVE sessions without logging in: the room's WebSocket events (decoded, viewer identities hashed with a salt before writing), a stream copy of the 720p video, and product details from public product pages. Post-processing extracts 16 kHz mono audio, VAD utterances (Silero, cut to 6–15 s), a keyframe every 5 s and a low-resolution evidence video, and checks the archive with a manifest of checksums. `ctl` operates a collection run (start, status, events, stop, wrap-up).

## Replay

`src/liveclaim/replay/` stages recorded sessions on HDFS and replays N of them into Kafka at their original pace (`--speed`, `--stagger`, `--from-min`, `--minutes`). The replay produces the messages the collector would publish when monitoring live, at their original pace; this is how 1–16 concurrent streams are simulated on one laptop.
