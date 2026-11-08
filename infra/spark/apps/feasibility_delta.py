"""Week-1 check 7 (docs/06-ke-hoach.md §5): Structured Streaming from Kafka into Delta Lake on HDFS.

Bronze: every event, appended once per micro-batch (Delta idempotent write: txnAppId + txnVersion,
so a batch replayed after a crash is not written twice). Silver: chat messages, MERGE upsert by
message id. Stopping the query and starting it again must resume from the checkpoint without
duplicates; `verify` compares the tables with the number of messages produced.

    spark-submit feasibility_delta.py run SECONDS
    spark-submit feasibility_delta.py verify EXPECTED_EVENTS
"""

import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

LAKE = "hdfs://namenode:8020/liveclaim/lake"
BRONZE = f"{LAKE}/bronze/feasibility_events"
SILVER = f"{LAKE}/silver/feasibility_chat"
CHECKPOINT = "hdfs://namenode:8020/liveclaim/_checkpoints/feasibility"
TOPIC = "lc.feasibility"

EVENT = T.StructType([
    T.StructField("msg_id", T.StringType()),
    T.StructField("session_id", T.StringType()),
    T.StructField("recv_ms", T.LongType()),
    T.StructField("method", T.StringType()),
    T.StructField("content", T.StringType()),
])


def write_batch(df, batch_id: int) -> None:
    df.persist()
    (df.write.format("delta").mode("append")
     .option("txnAppId", "feasibility-bronze").option("txnVersion", batch_id)  # fixed id: see q0_ingest.py docstring
     .partitionBy("event_date").save(BRONZE))
    chats = df.where("method = 'WebcastChatMessage'").select("msg_id", "session_id", "recv_ms", "content")
    chats.createOrReplaceTempView("chat_batch")
    df.sparkSession.sql(f"""
        MERGE INTO delta.`{SILVER}` t USING chat_batch s ON t.msg_id = s.msg_id
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *""")
    df.unpersist()


def run(spark: SparkSession, seconds: int) -> None:
    spark.sql(f"CREATE TABLE IF NOT EXISTS delta.`{SILVER}` "
              "(msg_id STRING, session_id STRING, recv_ms BIGINT, content STRING) USING DELTA")
    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", "kafka:9092").option("subscribe", TOPIC)
           .option("startingOffsets", "earliest").option("maxOffsetsPerTrigger", 3000).load())
    events = (raw.select(F.from_json(F.col("value").cast("string"), EVENT).alias("e"),
                         F.col("timestamp").alias("kafka_ts"))
              .select("e.*", "kafka_ts")
              .withColumn("event_date", F.to_date(F.timestamp_millis("recv_ms"))))
    query = (events.writeStream.foreachBatch(write_batch)
             .option("checkpointLocation", CHECKPOINT).trigger(processingTime="5 seconds").start())
    query.awaitTermination(seconds)
    progress = query.lastProgress or {}
    query.stop()
    print(f"stopped after {seconds} s; last batch {progress.get('batchId')}, "
          f"rows in last batch {progress.get('numInputRows')}")


def verify(spark: SparkSession, expected: int) -> None:
    bronze = spark.read.format("delta").load(BRONZE)
    silver = spark.read.format("delta").load(SILVER)
    b_rows, b_ids = bronze.count(), bronze.select("msg_id").distinct().count()
    s_rows, s_ids = silver.count(), silver.select("msg_id").distinct().count()
    chats = bronze.where("method = 'WebcastChatMessage'").select("msg_id").distinct().count()
    history = spark.sql(f"DESCRIBE HISTORY delta.`{BRONZE}`").count()
    print(f"bronze: {b_rows} rows, {b_ids} distinct ids (expected {expected}); {history} commits")
    print(f"silver: {s_rows} rows, {s_ids} distinct ids (expected {chats} chat messages)")
    ok = b_rows == b_ids == expected and s_rows == s_ids == chats
    print("VERIFY OK" if ok else "VERIFY FAILED")


if __name__ == "__main__":
    session = SparkSession.builder.appName("liveclaim-feasibility").getOrCreate()
    session.sparkContext.setLogLevel("WARN")
    if sys.argv[1] == "run":
        run(session, int(sys.argv[2]))
    else:
        verify(session, int(sys.argv[2]))
