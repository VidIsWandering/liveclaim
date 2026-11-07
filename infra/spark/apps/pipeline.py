"""LiveClaim streaming application (docs/04-he-thong.md §4): the queries of the alert path in one Spark
application, so that they share the worker's cores through FAIR pools.

    spark-submit pipeline.py q1 [q2 ...]

Q1  lc.utterance -> ASR service -> lc.transcript   (Served, T1)

Kafka sinks are at-least-once: a batch replayed after a crash sends its messages again, and readers
upsert by utterance id (principle 4). Every output carries the input's emitted_ms and its own wall
clock, so latency comes from data alone (principle 6).
"""

import sys
import time
from collections.abc import Iterator

import pandas as pd
import requests
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

KAFKA = "kafka:9092"
CHECKPOINTS = "hdfs://namenode:8020/liveclaim/_checkpoints"
ASR_URL = "http://asr:8000/transcribe"
ASR_BATCH = 16
ASR_RETRIES = 6  # about a minute of backoff, enough for a service restart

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


QUERIES = {"q1": q1}


if __name__ == "__main__":
    session = SparkSession.builder.appName("liveclaim-pipeline").getOrCreate()
    session.sparkContext.setLogLevel("WARN")
    for name in sys.argv[1:]:
        session.sparkContext.setLocalProperty("spark.scheduler.pool", name)
        QUERIES[name](session)
    session.streams.awaitAnyTermination()
