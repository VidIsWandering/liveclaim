"""LiveClaim streaming application (docs/04-he-thong.md §4): the queries of the alert path in one Spark
application, so that they share the worker's cores through FAIR pools.

    spark-submit pipeline.py q1 [q2 ...]

Q0  every lc.* topic -> Delta bronze on HDFS        (q0_ingest.py; long trigger, off the alert path)
Q1  lc.utterance -> ASR service -> lc.transcript   (Served, T1)
Q2  lc.transcript + lc.shopping -> claims with their product -> lc.claim   (Embedded T2, T3; state per session)
Q3  lc.claim -> lc.verdict for every claim, lc.alert when an alert rule fires  (state per session)

Q2 reads both topics in one source and keeps per session the HMM belief over the catalog (T3), the card
changes, and the last utterances if the T2 model reads context. Rows of one group arrive unordered inside
a micro-batch, so they are sorted first (docs/04-he-thong.md §10). Kafka sinks are at-least-once: a batch replayed after a crash sends its messages again, and readers
upsert by utterance id (principle 4). Every output carries the input's emitted_ms and its own wall
clock, so latency comes from data alone (principle 6).
"""

import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Iterator

import pandas as pd
import requests
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.streaming.state import GroupState, GroupStateTimeout

KAFKA = os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092")  # three brokers in the failure-test topology
CHECKPOINTS = "hdfs://namenode:8020/liveclaim/_checkpoints"
ASR_URL = "http://asr:8000/transcribe"
ASR_BATCH = 16
ASR_RETRIES = 6  # about a minute of backoff, enough for a service restart
T2_MODEL = "/opt/liveclaim/models/t2"
T2_URL = "http://claims:8000/extract"
WEBHDFS = "http://namenode:9870/webhdfs/v1/liveclaim/raw"
SESSION_IDLE_MS = 30 * 60 * 1000  # a session silent this long is over and its state is dropped

UTTERANCE = T.StructType([
    T.StructField("v", T.IntegerType()),
    T.StructField("session_id", T.StringType()),
    T.StructField("t_ms", T.LongType()),
    T.StructField("emitted_ms", T.LongType()),
    T.StructField("utterance_id", T.StringType()),
    T.StructField("start_ms", T.LongType()),
    T.StructField("end_ms", T.LongType()),
    T.StructField("audio_path", T.StringType()),
])
TRANSCRIPT = T.StructType([f for f in UTTERANCE.fields if f.name != "audio_path"] + [
    T.StructField("text", T.StringType()),
    T.StructField("audio_s", T.DoubleType()),
    T.StructField("asr_error", T.StringType()),
    T.StructField("transcribed_ms", T.LongType()),
])


CLAIM = T.StructType([
    T.StructField("v", T.IntegerType()),
    T.StructField("claim_id", T.StringType()),
    T.StructField("session_id", T.StringType()),
    T.StructField("utterance_id", T.StringType()),
    T.StructField("t_ms", T.LongType()),
    T.StructField("start_ms", T.LongType()),
    T.StructField("end_ms", T.LongType()),
    T.StructField("word_start", T.IntegerType()),
    T.StructField("word_end", T.IntegerType()),
    T.StructField("text", T.StringType()),
    T.StructField("aspect", T.StringType()),
    T.StructField("risk", T.StringType()),
    T.StructField("risk_score", T.DoubleType()),
    T.StructField("product", T.StringType()),
    T.StructField("product_score", T.DoubleType()),
    T.StructField("pinned", T.StringType()),
    T.StructField("emitted_ms", T.LongType()),
    T.StructField("transcribed_ms", T.LongType()),
    T.StructField("claimed_ms", T.LongType()),
])
SESSION_EVENT = T.StructType([*TRANSCRIPT.fields, T.StructField("kind", T.StringType()),
                              T.StructField("product_id", T.StringType())])
SESSION_STATE = T.StructType([T.StructField("json", T.StringType())])


def extractor():
    from liveclaim.t2 import shared_extractor
    return shared_extractor(T2_MODEL)


def extract_claims(model, items: list[tuple[str, list[str]]]) -> list[list]:
    """Claims of each utterance, in the Spark worker or from the T2 service (Embedded vs Served, T2_MODE).

    One utterance per model call: int8 activations are scaled per batch, so a batch's other utterances would shift
    the spans, and a replayed utterance would get new claim ids (principle 4).
    """
    if os.environ.get("T2_MODE", "embedded") != "served":
        return [model.extract([item])[0] for item in items]
    from liveclaim.t2 import Claim

    body = {"items": [{"text": text, "context": context} for text, context in items]}
    res = requests.post(T2_URL, json=body, timeout=120)
    res.raise_for_status()
    return [[Claim(**c) for c in row] for row in res.json()["items"]]


def load_catalog(session_id: str) -> tuple[list, list, dict]:
    """Product codes, names, and TikTok product id -> code, through a per-process cache (see shared_extractor)."""
    from liveclaim.t3 import session_catalog
    return session_catalog(session_id, WEBHDFS)


def post_with_retry(http: requests.Session, body: dict) -> list[dict]:
    for attempt in range(ASR_RETRIES):
        try:
            res = http.post(ASR_URL, json=body, timeout=120)
            res.raise_for_status()
            return res.json()["items"]
        except requests.RequestException:
            if attempt == ASR_RETRIES - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError


def transcribe(frames: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    http = requests.Session()
    for frame in frames:
        for i in range(0, len(frame), ASR_BATCH):
            part = frame.iloc[i:i + ASR_BATCH]
            items = part[["utterance_id", "session_id", "audio_path"]].to_dict("records")
            got = {r["utterance_id"]: r for r in post_with_retry(http, {"items": items})}
            now = int(time.time() * 1000)
            yield part.drop(columns="audio_path").assign(
                text=[got[u].get("text") for u in part["utterance_id"]],
                audio_s=[got[u].get("audio_s") for u in part["utterance_id"]],
                asr_error=[got[u].get("error") for u in part["utterance_id"]],
                transcribed_ms=now)


def session_claims(key: tuple, frames: Iterator[pd.DataFrame], state: GroupState) -> Iterator[pd.DataFrame]:
    """Claims of one session's new utterances, each with the product the tracker is on at that moment."""
    from liveclaim.t3 import PinHistory, ProductTracker

    if state.hasTimedOut:
        state.remove()
        return
    session_id = key[0]
    model = extractor()
    saved = json.loads(state.get[0]) if state.exists else {}
    codes, names, by_id = load_catalog(session_id)
    belief = saved.get("belief")
    tracker = ProductTracker(codes, names, belief=belief if belief and len(belief) == len(codes) + 1 else None) \
        if codes else None
    pins = PinHistory(saved.get("pins"))
    recent = saved.get("recent", [])
    rows = pd.concat(list(frames))
    for card in rows[rows["kind"].isin(["pop", "unpop"])].sort_values("t_ms").itertuples(index=False):
        pins.add(int(card.t_ms), by_id.get(str(card.product_id)) if card.kind == "pop" else None)
    utts = rows[rows["kind"].isna() & rows["text"].notna() & (rows["text"] != "")].sort_values("start_ms")
    items = []
    for text in utts["text"]:
        items.append((text, list(recent)))
        recent = [*recent, text][-model.context:] if model.context else []
    now = int(time.time() * 1000)
    out = []
    extracted = extract_claims(model, items)
    for claims, row in zip(extracted, utts.itertuples(index=False), strict=True):
        pinned = pins.at(int(row.end_ms))
        product, score = tracker.step(row.text, pinned) if tracker else (None, None)
        for c in claims:
            digest = hashlib.sha1(f"{row.utterance_id}:{c.start}:{c.end}:{c.aspect}".encode()).hexdigest()[:16]
            out.append({"v": 1, "claim_id": digest, "session_id": session_id, "utterance_id": row.utterance_id,
                        "t_ms": row.t_ms, "start_ms": row.start_ms, "end_ms": row.end_ms, "word_start": c.start,
                        "word_end": c.end, "text": c.text, "aspect": c.aspect, "risk": c.risk,
                        "risk_score": c.risk_score, "product": product, "product_score": score, "pinned": pinned,
                        "emitted_ms": row.emitted_ms, "transcribed_ms": row.transcribed_ms, "claimed_ms": now})
    state.update((json.dumps({"belief": tracker.belief.tolist() if tracker else None, "pins": pins.changes,
                              "recent": recent}, ensure_ascii=False),))
    state.setTimeoutDuration(SESSION_IDLE_MS)
    if out:
        yield pd.DataFrame(out, columns=CLAIM.fieldNames())


def clean(value):
    """JSON-safe value of a pandas cell: NaN is null, numpy scalars are Python numbers."""
    if isinstance(value, float) and math.isnan(value):
        return None
    return value.item() if hasattr(value, "item") else value


def session_alerts(key: tuple, frames: Iterator[pd.DataFrame], state: GroupState) -> Iterator[pd.DataFrame]:
    """A verdict for each claim, and the alerts it fires. Rows go to their topic through the `topic` column."""
    from liveclaim.alerts import AlertRules, judge

    if state.hasTimedOut:
        state.remove()
        return
    rules = AlertRules(json.loads(state.get[0]) if state.exists else None)
    rows = pd.concat(list(frames)).sort_values("end_ms")
    now = int(time.time() * 1000)
    out = []
    for record in rows.to_dict("records"):
        verdict = judge({k: clean(v) for k, v in record.items()})
        out.append(("lc.verdict", key[0], json.dumps({**verdict, "judged_ms": now}, ensure_ascii=False)))
        out += [("lc.alert", key[0], json.dumps({**alert, "created_ms": now}, ensure_ascii=False))
                for alert in rules.on_claim(verdict)]
    state.update((json.dumps(rules.state(), ensure_ascii=False),))
    state.setTimeoutDuration(SESSION_IDLE_MS)
    if out:
        yield pd.DataFrame(out, columns=["topic", "key", "value"])


def read_topic(spark: SparkSession, topic: str, schema: T.StructType):
    raw = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", KAFKA).option("subscribe", topic)
           .option("startingOffsets", "latest").option("failOnDataLoss", "false").load())
    return raw.select(F.from_json(F.col("value").cast("string"), schema).alias("m")).select("m.*")


def to_kafka(df, topic: str, name: str, trigger: str):
    out = df.select(F.col("session_id").alias("key"), F.to_json(F.struct(*df.columns)).alias("value"))
    return (out.writeStream.format("kafka").option("kafka.bootstrap.servers", KAFKA).option("topic", topic)
            .option("checkpointLocation", f"{CHECKPOINTS}/{name}").queryName(name).trigger(processingTime=trigger).start())


def q1(spark: SparkSession):
    return to_kafka(read_topic(spark, "lc.utterance", UTTERANCE).mapInPandas(transcribe, TRANSCRIPT),
                    "lc.transcript", "q1_transcribe", "2 seconds")


def q2(spark: SparkSession):
    claims = (read_topic(spark, "lc.transcript,lc.shopping", SESSION_EVENT).groupBy("session_id")
              .applyInPandasWithState(session_claims, CLAIM, SESSION_STATE, "append",
                                      GroupStateTimeout.ProcessingTimeTimeout))
    return to_kafka(claims, "lc.claim", "q2_products", "2 seconds")


def q3(spark: SparkSession):
    routed = T.StructType([T.StructField(n, T.StringType()) for n in ("topic", "key", "value")])
    rows = (read_topic(spark, "lc.claim", CLAIM).groupBy("session_id")
            .applyInPandasWithState(session_alerts, routed, SESSION_STATE, "append",
                                    GroupStateTimeout.ProcessingTimeTimeout))
    return (rows.writeStream.format("kafka").option("kafka.bootstrap.servers", KAFKA)
            .option("checkpointLocation", f"{CHECKPOINTS}/q3_alerts").queryName("q3_alerts")
            .trigger(processingTime="2 seconds").start())


def q0(spark: SparkSession):
    import q0_ingest
    return q0_ingest.start(spark)


QUERIES = {"q0": q0, "q1": q1, "q2": q2, "q3": q3}


if __name__ == "__main__":
    session = SparkSession.builder.appName("liveclaim-pipeline").getOrCreate()
    session.sparkContext.setLogLevel("WARN")
    for name in sys.argv[1:]:
        session.sparkContext.setLocalProperty("spark.scheduler.pool", name)
        QUERIES[name](session)
    session.streams.awaitAnyTermination()
