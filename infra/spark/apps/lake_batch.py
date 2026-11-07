"""Batch layers of the lake (docs/04-he-thong.md §5): bronze to silver to gold, and upkeep.

    spark-submit --master 'local[2]' lake_batch.py silver | gold | maintain

Streaming only appends to bronze, so nothing races it here: each silver and gold table has this job as its one
writer. Silver keeps the latest version of each claim and alert (a replay or a recovery may repeat them) by MERGE
on the id, so a rerun changes nothing. Gold is rebuilt from silver. Runs in local mode because the streaming
application holds the worker's cores; Airflow schedules it (infra/airflow/dags/liveclaim.py).
"""

import sys

from pyspark.errors import AnalysisException
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

LAKE = "hdfs://namenode:8020/liveclaim/lake"
BRONZE = f"{LAKE}/bronze/events"
SILVER_CLAIMS = f"{LAKE}/silver/claims"
SILVER_ALERTS = f"{LAKE}/silver/alerts"
GOLD_REPORT = f"{LAKE}/gold/session_report"
GOLD_LATENCY = f"{LAKE}/gold/latency"
RETAIN_HOURS = 168

CLAIM = T.StructType([
    T.StructField("claim_id", T.StringType()), T.StructField("session_id", T.StringType()),
    T.StructField("utterance_id", T.StringType()), T.StructField("start_ms", T.LongType()),
    T.StructField("end_ms", T.LongType()), T.StructField("text", T.StringType()), T.StructField("aspect", T.StringType()),
    T.StructField("risk", T.StringType()), T.StructField("risk_score", T.DoubleType()),
    T.StructField("product", T.StringType()), T.StructField("product_score", T.DoubleType()),
    T.StructField("rules", T.ArrayType(T.StringType())), T.StructField("emitted_ms", T.LongType()),
    T.StructField("transcribed_ms", T.LongType()), T.StructField("claimed_ms", T.LongType()),
    T.StructField("judged_ms", T.LongType()),
])
ALERT = T.StructType([
    T.StructField("alert_id", T.StringType()), T.StructField("kind", T.StringType()),
    T.StructField("session_id", T.StringType()), T.StructField("product", T.StringType()),
    T.StructField("risk", T.StringType()), T.StructField("rules", T.ArrayType(T.StringType())),
    T.StructField("texts", T.ArrayType(T.StringType())), T.StructField("end_ms", T.LongType()),
    T.StructField("emitted_ms", T.LongType()), T.StructField("created_ms", T.LongType()),
])


def latest(spark: SparkSession, topic: str, schema: T.StructType, key: str):
    """The last message of each id on a topic."""
    rows = (spark.read.format("delta").load(BRONZE).where(F.col("topic") == topic)
            .select("ingest_ms", F.from_json("payload", schema).alias("m")).select("ingest_ms", "m.*"))
    rank = Window.partitionBy(key).orderBy(F.col("ingest_ms").desc())
    return rows.withColumn("_rank", F.row_number().over(rank)).where("_rank = 1").drop("_rank", "ingest_ms")


def exists(spark: SparkSession, path: str) -> bool:
    try:
        spark.read.format("delta").load(path)
    except AnalysisException:
        return False
    return True


def upsert(spark: SparkSession, frame, path: str, key: str) -> None:
    if not exists(spark, path):
        frame.write.format("delta").save(path)
        return
    frame.createOrReplaceTempView("incoming")
    spark.sql(f"MERGE INTO delta.`{path}` t USING incoming s ON t.{key} = s.{key} "
              "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *")


def silver(spark: SparkSession) -> None:
    upsert(spark, latest(spark, "lc.verdict", CLAIM, "claim_id"), SILVER_CLAIMS, "claim_id")
    upsert(spark, latest(spark, "lc.alert", ALERT, "alert_id"), SILVER_ALERTS, "alert_id")
    print("silver:", spark.read.format("delta").load(SILVER_CLAIMS).count(), "claims,",
          spark.read.format("delta").load(SILVER_ALERTS).count(), "alerts")


def gold(spark: SparkSession) -> None:
    claims = spark.read.format("delta").load(SILVER_CLAIMS)
    alerts = spark.read.format("delta").load(SILVER_ALERTS)
    counts = claims.groupBy("session_id", "product", "aspect").agg(
        F.count("*").alias("claims"),
        F.sum(F.when(F.col("risk") == "VI_PHAM", 1).otherwise(0)).alias("violations"),
        F.sum(F.when(F.col("risk") == "CAN_CAN_CU", 1).otherwise(0)).alias("needs_evidence"),
        F.min("start_ms").alias("first_ms"), F.max("end_ms").alias("last_ms"))
    fired = alerts.groupBy("session_id", "product").agg(F.count("*").alias("alerts"))
    report = counts.join(fired, ["session_id", "product"], "left").fillna({"alerts": 0})
    report.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(GOLD_REPORT)
    stages = {"claim": "claimed_ms", "verdict": "judged_ms"}
    latency = claims.select("session_id", *[((F.col(c) - F.col("emitted_ms")) / 1000).alias(n) for n, c in stages.items()])
    summary = latency.groupBy("session_id").agg(
        F.count("*").alias("claims"), *[F.percentile_approx(n, 0.95).alias(f"{n}_p95_s") for n in stages])
    summary.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(GOLD_LATENCY)
    print("gold:", report.count(), "report rows,", summary.count(), "sessions")


def maintain(spark: SparkSession) -> None:
    """Small files from frequent commits are the known cost of streaming into Delta."""
    for path in (BRONZE, SILVER_CLAIMS, SILVER_ALERTS):
        before = spark.sql(f"DESCRIBE DETAIL delta.`{path}`").first()["numFiles"]
        spark.sql(f"OPTIMIZE delta.`{path}`")
        spark.sql(f"VACUUM delta.`{path}` RETAIN {RETAIN_HOURS} HOURS")
        after = spark.sql(f"DESCRIBE DETAIL delta.`{path}`").first()["numFiles"]
        print(f"{path}: {before} -> {after} files")


if __name__ == "__main__":
    session = SparkSession.builder.appName(f"liveclaim-lake-{sys.argv[1]}").getOrCreate()
    session.sparkContext.setLogLevel("WARN")
    {"silver": silver, "gold": gold, "maintain": maintain}[sys.argv[1]](session)
