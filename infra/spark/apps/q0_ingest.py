"""Q0 ingest (docs/04-he-thong.md §4): the input and derived topics into one Delta bronze table on HDFS.

One streaming query subscribes to the lc.* topics and appends each micro-batch to
bronze/events, partitioned by date and topic, with a Delta idempotent write (txnAppId + txnVersion
= batch id) so a batch replayed after a crash is not written twice. The app id carries the query id, which lives in
the checkpoint: with a fixed app id, a deleted checkpoint restarts batch ids at 0 and Delta silently skips every
batch up to the old highest id as already written (found 08/11: the replays of the first benchmark repetition were
lost this way, and the query reported 0 input rows because a skipped batch never reads its source). One table means one commit per
batch: with a table per topic a batch needed six commits and took about 22 s on HDFS. Rows keep
the raw JSON payload, the common fields, the Kafka coordinates and `ingest_ms`, so ingest latency is
ingest_ms - emitted_ms. Bronze is not on the alert path, so the trigger is long (Q0_TRIGGER, default
30 seconds; a longer one means fewer, larger commits that compete less with Q1 and Q23 for the cores).

    spark-submit q0_ingest.py run SECONDS     # SECONDS=0: run until stopped
    spark-submit q0_ingest.py stats

`pipeline.py q0` starts the same query inside the streaming application.
"""

import os
import sys
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

TRIGGER = os.environ.get("Q0_TRIGGER", "30 seconds")
TOPICS = ["lc.session", "lc.utterance", "lc.keyframe", "lc.comment", "lc.shopping", "lc.room",
          "lc.transcript", "lc.claim", "lc.verdict", "lc.alert"]
EVENTS = "hdfs://namenode:8020/liveclaim/lake/bronze/events"
CHECKPOINT = "hdfs://namenode:8020/liveclaim/_checkpoints/q0_ingest"
COMMON = T.StructType([
    T.StructField("v", T.IntegerType()),
    T.StructField("session_id", T.StringType()),
    T.StructField("t_ms", T.LongType()),
    T.StructField("emitted_ms", T.LongType()),
])


def writer(query: dict):
    """The foreachBatch function, keyed by the id of the query that runs it (filled in once the query starts)."""
    def write_batch(df, batch_id: int) -> None:
        while "id" not in query:  # the first batch can fire before start() returns
            time.sleep(0.05)
        (df.write.format("delta").mode("append").option("txnAppId", f"q0-ingest-{query['id']}")
         .option("txnVersion", batch_id).partitionBy("event_date", "topic").save(EVENTS))
    return write_batch


def start(spark: SparkSession):
    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092")).option("subscribe", ",".join(TOPICS))
           .option("startingOffsets", "earliest").option("failOnDataLoss", "false")
           .option("kafka.fetch.max.wait.ms", os.environ.get("KAFKA_FETCH_WAIT_MS", "20")).load())  # see pipeline.py
    rows = (raw.select("topic", "partition", "offset", F.col("timestamp").alias("kafka_ts"),
                       F.col("value").cast("string").alias("payload"))
            .withColumn("c", F.from_json("payload", COMMON)).select("*", "c.*").drop("c")
            .withColumn("ingest_ms", F.unix_millis(F.current_timestamp()))
            .withColumn("event_date", F.to_date(F.timestamp_millis("emitted_ms"))))
    query: dict = {}
    started = (rows.writeStream.foreachBatch(writer(query)).option("checkpointLocation", CHECKPOINT)
               .queryName("q0_ingest").trigger(processingTime=TRIGGER).start())
    query["id"] = started.id  # the same across restarts from one checkpoint, new when the checkpoint is deleted
    return started


def run(spark: SparkSession, seconds: int) -> None:
    query = start(spark)
    if seconds <= 0:
        query.awaitTermination()
        return
    query.awaitTermination(seconds)
    for _ in range(120):  # let the running batch finish: stopping mid-batch cancels its jobs
        if not query.status["isTriggerActive"]:
            break
        time.sleep(0.5)
    query.stop()


def stats(spark: SparkSession) -> None:
    df = spark.read.format("delta").load(EVENTS)
    commits = spark.sql(f"DESCRIBE HISTORY delta.`{EVENTS}`").count()
    print(f"bronze/events: {df.count()} rows, {commits} commits, "
          f"duplicates {df.count() - df.select('topic', 'partition', 'offset').distinct().count()}")
    for topic in TOPICS:
        part = df.where(F.col("topic") == topic)
        lag = part.select((F.col("ingest_ms") - F.col("emitted_ms")).alias("lag"))
        q = lag.approxQuantile("lag", [0.5, 0.95], 0.01) if part.count() else [0, 0]
        print(f"  {topic}: {part.count()} rows, {part.select('session_id').distinct().count()} sessions, "
              f"ingest lag p50 {q[0] / 1000:.1f} s p95 {q[1] / 1000:.1f} s")


if __name__ == "__main__":
    session = SparkSession.builder.appName("liveclaim-q0-ingest").getOrCreate()
    session.sparkContext.setLogLevel("WARN")
    if sys.argv[1] == "run":
        run(session, int(sys.argv[2]))
    else:
        stats(session)
