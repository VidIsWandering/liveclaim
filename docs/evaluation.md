# Evaluation

## Protocol

- **Models**: selected on val (7 held-out train channels) and dev (6 channels), then scored once on test (6 channels never seen in training, two per seller group). Labels are described in [dataset.md](dataset.md).
- **System**: N recorded sessions (1, 2, 4, 8, 16) replayed into Kafka at real-time speed on one laptop (Intel i7-1355U, 10 cores, 15 W; 32 GB RAM; CPU inference only; Spark with 4 cores). After 5 minutes of warm-up, 30 minutes are measured per N. Latency is computed from the timestamps in the messages (`scripts/topic_latency.py`); the protocol is `scripts/benchmark_protocol.py`.

## Models

| Task, metric | Val | Dev | Test | Test 95% interval |
|---|---|---|---|---|
| T2 span F1, partial (P / R) | 0.474 (0.455 / 0.495) | 0.392 (0.426 / 0.363) | 0.431 (0.429 / 0.433) | [0.396, 0.467] |
| T2 span F1, strict | 0.127 | 0.081 | 0.083 | [0.064, 0.105] |
| T2 token-level F1 | 0.626 | 0.551 | 0.589 | [0.557, 0.619] |
| T2 risk-level macro-F1 on gold spans | 0.806 | 0.688 | 0.709 | [0.655, 0.757] |
| T3 product of a claim, online (catalog products) | 0.744 (0.842) | 0.675 (0.788) | 0.548 (0.595) | [0.512, 0.582] |
| T3 pinned card only (catalog products) | 0.758 (0.858) | 0.662 (0.773) | 0.427 (0.463) | [0.390, 0.461] |
| T4 deployed level rule, macro-F1 | 0.795 | 0.725 | 0.716 | [0.667, 0.762] |
| T4 citations from precedents matching the reviewed rule | 0.88 | 0.79 | 0.83 | [0.80, 0.87] |
| T5 intent macro-F1, deployed combination | | 0.675 | 0.717 | [0.634, 0.783] |

Intervals are percentile bootstraps (2,000 resamples) over the unit each metric counts: utterances for T2, claims for T3 and T4, comments for T5; Wilson for the citation rate (`scripts/test_intervals.py`). T3's errors cluster by channel, so resampling whole test windows gives a much wider interval, [0.325, 0.778]. Paired differences: T5 deployed minus rules +0.174 [0.086, 0.259]; T3 online minus pinned card +0.121 [0.010, 0.321] by window; T4 deployed rule minus T2 +0.005 [−0.036, 0.047], so the rule is chosen for how it spreads recall across levels, not for macro-F1.

Spans are long (10–12 syllables on average), which keeps strict span F1 low; the partial score and the utterance-level scores below are the useful ones.

### T1 on 120 test utterances of layer D

| Configuration | WER [95%] | CER | Names right / 20 | RTF |
|---|---|---|---|---|
| PhoWhisper-large (the text that was corrected, so optimistic) | 0.107 [0.090, 0.127] | 0.081 | 3 | GPU |
| Zipformer 30M, beam | 0.151 [0.132, 0.171] | 0.108 | 3 | 0.029 |
| Zipformer 70k hours, beam | 0.155 [0.137, 0.174] | 0.112 | 5 | 0.039 |
| **Zipformer 70k hours, beam, hotwords 3.0 (deployed)** | 0.155 [0.137, 0.174] | 0.114 | 5 | 0.038 |

### T2 at utterance level with both transcript sources (F1)

| | Dev, PhoWhisper | Dev, Zipformer | Test, PhoWhisper | Test, Zipformer |
|---|---|---|---|---|
| Utterance has a claim | 0.780 | 0.772 | 0.786 | 0.797 |
| Utterance at "needs evidence" or above | 0.703 | 0.694 | 0.703 | 0.735 |
| Utterance has a violation | 0.519 (9) | 0.615 | 0.432 (42) | 0.462 |
| Highest-level macro-F1 (4 classes) | 0.615 | 0.635 | 0.588 | 0.612 |

The streaming ASR transcript costs nothing against PhoWhisper at utterance level.

### T4 on test: deciding the risk level

| Rule | Macro-F1 | Violation P / R |
|---|---|---|
| T2 alone | 0.711 | 0.74 / 0.54 |
| Vote of 7 precedents | 0.739 | 0.87 / 0.59 |
| Higher of the two | 0.709 | 0.71 / 0.65 |
| **Deployed: higher of the two, violation only when the vote agrees** | **0.716** | **0.87 / 0.59** |

### T4 on test: quality of the drafted reasons

102 drafts, rated blind by Claude Opus and reviewed by the author, on two 1–5 scales: **fits the law** (are the provisions right for the claim, does the reasoning point to the right level) and **follows the evidence** (does it stay with what the seller said).

| Drafts (count) | v1: law / evidence | v1: both ≥ 4 | v2: law / evidence | v2: both ≥ 4 |
|---|---|---|---|---|
| System level violation (22) | 4.27 / 4.59 | 16 | 4.27 / 4.68 | 17 |
| System level needs evidence (62) | 2.37 / 3.52 | 9 | 3.06 / 4.03 | 29 |
| System level no risk (18) | 3.11 / 3.89 | 6 | 3.94 / 3.83 | 15 |
| System level right (70) | 3.39 / 4.03 | 27 | 4.36 / 4.44 | 59 |
| System level wrong (32) | 1.88 / 3.34 | 4 | 1.56 / 3.47 | 2 |
| **All (102)** | 2.91 / 3.81 | 31 | **3.48 / 4.14** | **61** |

### T5 on 560 test comments (11 complaints)

| Method | Intent macro-F1 | Counting copies | Complaint F1 |
|---|---|---|---|
| Rules | 0.542 | 0.562 | 0.14 |
| Classifier | 0.711 | 0.703 | 0.56 |
| **Classifier + the rules' complaint label (deployed)** | **0.717** | 0.707 | 0.57 |

## Latency and throughput

The deployed pipeline (T5 classifier inside Q23), clean state per N, 5 minutes of warm-up, 30 measured minutes. The last column is the claim p95 range over the repetitions with bronze writes (four at N = 1, 2; three at 4, 8, 16).

| N | Transcript p95 | Claim p50 / p95 | Alert p95 (alerts) | Claims per minute | Kafka backlog: max, end | Claim p95 over repetitions |
|---|---|---|---|---|---|---|
| 1 | 2.7 s | 3.7 / 4.7 s | 4.3 s (3) | 6.2 | 1, 0 | 4.7–6.6 s |
| 2 | 2.9 s | 3.8 / 4.9 s | 4.7 s (16) | 11.5 | 3, 0 | 4.8–7.0 s |
| 4 | 3.2 s | 3.9 / 6.4 s | 6.3 s (26) | 20.8 | 5, 0 | 6.0–6.4 s |
| 8 | 3.6 s | 4.6 / 7.9 s | 7.9 s (55) | 35.5 | 7, 0 | 7.4–7.9 s |
| 16 | 6.2 s | 7.1 / 11.8 s | 12.8 s (137) | 82.2 | 15, 0 | 11.1–11.8 s |
| 8, with LLM | 7.5 s | 8.0 / 14.6 s | 16.2 s (48) | 34.9 | 15, 0 | – |

The targets were a claim p95 of 20 s or less and an alert with its legal basis within 120 s. Sixteen streams, the most measured on this laptop, meet both without the LLM.

**Bronze writes** (`scripts/q0_trigger_bench.py`, same protocol at N = 16, only Q0 changed):

| Q0 | Transcript p95 | Claim p50 / p95 | Spark worker CPU |
|---|---|---|---|
| Trigger 30 s (deployed) | 6.2 s | 7.1 / 11.8 s | 288% |
| Trigger 120 s | 5.2 s | 6.0 / 10.4 s | 273% |
| Off | 4.3 s | 5.6 / 7.4 s | 266% |

Bronze writes cost about 4.4 s of the claim p95 at 16 streams, most of the growth from 1 to 16 streams: each Q0 batch is one Delta commit on HDFS, and Q1 and Q23 wait for cores meanwhile. A 120 s trigger wins back 1.4 s for bronze that is up to two minutes old; both settings are far below the 20 s target, so 30 s stays. On a cluster, Q0 belongs in its own Spark application.

**An LLM on the same machine at 16 streams**:

| LLM setting | Claim p50 / p95 | Transcript p95 | Drafts done / asked | Median draft wait | LLM CPU |
|---|---|---|---|---|---|
| No LLM | 6.8 / 11.1 s | 5.9 s | – | – | – |
| 4 threads, one alert opened per minute | 19.1 / 28.0 s | 18.4 s | 29 / 35 | 267 s | 374% |
| Capped at 2 CPUs, one alert per minute | 12.9 / 19.1 s | 12.0 s | 29 / 34 | 750 s | 192% |
| 4 threads, one alert per 3 minutes | 10.4 / 24.6 s | 15.1 s | 10 / 11 | 58 s | 142% |
| Capped at 2 CPUs, one alert per 3 minutes | 11.3 / 23.8 s | 14.5 s | 10 / 11 | 121 s | 113% |

The LLM competes with ASR and Spark for the same cores, so drafts are written only on request and the LLM's CPU share can be capped.

## Embedded and Served (T2)

Full protocol on the deployed pipeline, at 8 and 16 streams; Served recreates the Spark containers with `T2_MODE=served` and calls the `claims` service per utterance.

| N = 8 / 16 | Embedded | Served |
|---|---|---|
| Claim p50 / p95 | 4.6 / 7.9 s; 7.1 / 11.8 s | 4.5 / 7.7 s; 7.2 / 11.9 s |
| Alert p95 | 7.9 / 12.8 s | 7.0 / 12.3 s |
| Claims | 1,066 / 2,466 | 1,066 / 2,466 |
| Spark worker memory, max | 5.0 / 5.0 GiB | 2.7 / 2.8 GiB |
| T2 service | – | 6% / 10% CPU, 0.67 GiB |
| Output | | identical (372/372 in an earlier run) once both use the same onnxruntime version |
| Operations | no extra service; a model change restarts the query | model updated on its own, can use a GPU; one more service to keep alive |

## Failure scenarios

Run on the cluster topology (three brokers with replication 3, two Spark workers); claims are compared with a baseline run by id.

| Scenario | Claims lost / extra | Duplicate messages | p95 | Max |
|---|---|---|---|---|
| Baseline | 167 claims | 0 | 6.9 s | 10.4 s |
| One broker stopped | 0 / 0 | 0 | 5.6 s | 7.0 s |
| One Spark worker killed | 0 / 0 | 0 | 8.0 s | 9.3 s |
| ASR service restarted | 0 / 0 | 0 | 7.6 s | 9.1 s |
| Driver killed, resubmitted after 60 s | 0 / 0 | 1 | 66.5 s | 90.0 s |

## Extrapolation to about 3,500 concurrent streams

About 2.5 million livestream sales sessions a month in Vietnam (AccessTrade, 2024) is roughly 3,500 concurrent one-hour streams on average.

| Component | Per stream (measured) | At 3,500 streams |
|---|---|---|
| Utterances | 7.3 per minute | about 425 per second |
| Kafka messages (all topics) | 0.83 per second | about 2,900 per second |
| ASR (CPU) | 0.04 cores | about 140 cores |
| Spark (Q0, Q1, Q23) | 0.03–0.18 cores | about 120–630 cores |
| LLM drafts (if drafted for every alert) | 0.19 per minute | about 690 per minute |
| Storage | 208 MB per hour | about 17.5 TB per day; 6.4 PB per year before replication |

Kafka's message rate is modest; the cost sits in ASR and Spark CPU, which scale out by partitions and workers, and in storage, which is why the lake is on HDFS.
