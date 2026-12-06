"""LiveClaim streaming application (docs/04-he-thong.md §4): the queries of the alert path in one Spark
application, so that they share the worker's cores through FAIR pools.

    spark-submit pipeline.py q0 q1 q23        (the default; q2 q3 instead of q23 runs the two halves apart)

Q0   every lc.* topic -> Delta bronze on HDFS        (q0_ingest.py; long trigger, off the alert path)
Q1   lc.utterance -> ASR service -> lc.transcript   (Served, T1)
Q23  lc.transcript + lc.shopping + lc.comment + lc.vision -> lc.claim, lc.verdict, lc.signal, lc.alert,
     lc.vision_request   (T2 Embedded or Served, T3 with the VLM Served, T5, alert rules; state per session)
Q2   the claim half of Q23 alone -> lc.claim; Q3 the alert half alone, from lc.claim

Q23 is Q2 and Q3 fused: each stateful operator in the chain costs about a second a batch whatever the load
(timeout check, state commit), so one operator halved latency at 16 streams with identical output
(docs/04-he-thong.md, Q23). It keeps per session the HMM belief over the catalog (T3), the card changes, the last
utterances if the T2 model reads context, the tracker's product history that T5 links comments with, when it last
asked the VLM, and the alert rules' dedupe state. The VLM (services/vlm.py) answers about a minute later on lc.vision;
the answer enters the tracker as evidence, so it is a loop through Kafka rather than a call inside the batch. T5 lives here rather than in a Q4 of its own for the same reason: its product state is T3's. Rows of one group arrive unordered
inside a micro-batch, so they are sorted first (docs/04-he-thong.md §10). Kafka sinks are at-least-once: a batch
replayed after a crash sends its messages again, and readers upsert by id (principle 4). Every output carries the
input's emitted_ms and its own wall clock, so latency comes from data alone (principle 6).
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
from pyspark.sql.streaming import StreamingQueryListener
from pyspark.sql.streaming.state import GroupState, GroupStateTimeout

KAFKA = os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092")  # three brokers in the failure-test topology
CHECKPOINTS = "hdfs://namenode:8020/liveclaim/_checkpoints"
ASR_URL = "http://asr:8000/transcribe"
ASR_BATCH = 16
SERVICE_RETRIES = 6  # about a minute of backoff, enough for a service restart
T2_MODEL = "/opt/liveclaim/models/t2"
T5_MODEL = "/opt/liveclaim/models/t5"  # the intent classifier; without it T5 falls back on the rules
T2_URL = "http://claims:8000/extract"
WEBHDFS = "http://namenode:9870/webhdfs/v1/liveclaim/raw"
SESSION_IDLE_MS = 30 * 60 * 1000  # a session silent this long is over and its state is dropped
# A task reading a few records from a partition waited out the consumer's 500 ms default every time (4 ms of CPU,
# 505 ms of wall clock); at 20 ms it takes about 65 ms. Q0 alone reads some 50 partitions a batch.
FETCH_WAIT_MS = os.environ.get("KAFKA_FETCH_WAIT_MS", "20")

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
                              T.StructField("product_id", T.StringType()), T.StructField("comment_id", T.StringType()),
                              T.StructField("product", T.StringType())])  # the VLM's answer, on lc.vision
SESSION_STATE = T.StructType([T.StructField("json", T.StringType())])


def served() -> bool:
    return os.environ.get("T2_MODE", "embedded") == "served"


def extractor():
    """The T2 model in this worker (Embedded); None when the T2 service holds it (Served)."""
    if served():
        return None
    from liveclaim.t2 import shared_extractor
    return shared_extractor(T2_MODEL)


def t2_context() -> int:
    """How many previous utterances T2 reads, from its config alone: a Served worker never loads the weights."""
    with open(f"{T2_MODEL}/t2.json", encoding="utf-8") as f:
        return json.load(f)["context"]


def extract_claims(model, items: list[tuple[str, list[str]]]) -> list[list]:
    """Claims of each utterance, in the Spark worker or from the T2 service (Embedded vs Served, T2_MODE).

    One utterance per model call: int8 activations are scaled per batch, so a batch's other utterances would shift
    the spans, and a replayed utterance would get new claim ids (principle 4).
    """
    if not served():
        return [model.extract([item])[0] for item in items]
    from liveclaim.t2 import Claim

    body = {"items": [{"text": text, "context": context} for text, context in items]}
    return [[Claim(**c) for c in row] for row in post_with_retry(requests.Session(), T2_URL, body)]


def load_catalog(session_id: str) -> tuple[list, list, dict]:
    """Product codes, names, and TikTok product id -> code, through a per-process cache (see shared_extractor)."""
    from liveclaim.t3 import session_catalog
    return session_catalog(session_id, WEBHDFS)


def post_with_retry(http: requests.Session, url: str, body: dict) -> list[dict]:
    """A service call that outlasts a restart of the service; Spark's own task retries come back within seconds."""
    for attempt in range(SERVICE_RETRIES):
        try:
            res = http.post(url, json=body, timeout=120)
            res.raise_for_status()
            return res.json()["items"]
        except requests.RequestException:
            if attempt == SERVICE_RETRIES - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError


def transcribe(frames: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    http = requests.Session()
    for frame in frames:
        for i in range(0, len(frame), ASR_BATCH):
            part = frame.iloc[i:i + ASR_BATCH]
            items = part[["utterance_id", "session_id", "audio_path"]].to_dict("records")
            got = {r["utterance_id"]: r for r in post_with_retry(http, ASR_URL, {"items": items})}
            now = int(time.time() * 1000)
            yield part.drop(columns="audio_path").assign(
                text=[got[u].get("text") for u in part["utterance_id"]],
                audio_s=[got[u].get("audio_s") for u in part["utterance_id"]],
                asr_error=[got[u].get("error") for u in part["utterance_id"]],
                transcribed_ms=now)


def claims_of(session_id: str, rows: pd.DataFrame, saved: dict) -> tuple[list[dict], dict, list[dict]]:
    """Claims of one session's new utterances, each with the product the tracker is on at that moment, and the
    requests to the VLM where the tracker is unsure."""
    from liveclaim.t3 import PinHistory, ProductTracker, ask_vlm
    from liveclaim.t5 import ProductHistory

    model = extractor()
    context = t2_context()
    codes, names, by_id = load_catalog(session_id)
    belief = saved.get("belief")
    tracker = ProductTracker(codes, names, belief=belief if belief and len(belief) == len(codes) + 1 else None) \
        if codes else None
    pins = PinHistory(saved.get("pins"))
    history = ProductHistory(saved.get("products"))
    recent = saved.get("recent", [])
    for card in rows[rows["kind"].isin(["pop", "unpop"])].sort_values("t_ms").itertuples(index=False):
        pins.add(int(card.t_ms), by_id.get(str(card.product_id)) if card.kind == "pop" else None)
    if tracker:  # answers about utterances already passed come before this batch's utterances
        for seen in rows[(rows["kind"] == "vision") & rows["product"].notna()].sort_values("t_ms").itertuples():
            tracker.observe(seen.product)
    said, asked, asks = saved.get("said", []), saved.get("asked"), []
    utts = rows[rows["kind"].isna() & rows["comment_id"].isna() & rows["text"].notna() & (rows["text"] != "")]
    utts = utts.sort_values("start_ms")
    items = []
    for text in utts["text"]:
        items.append((text, list(recent)))
        recent = [*recent, text][-context:] if context else []
    now = int(time.time() * 1000)
    out = []
    extracted = extract_claims(model, items)
    for claims, row in zip(extracted, utts.itertuples(index=False), strict=True):
        pinned = pins.at(int(row.end_ms))
        product, score = tracker.step(row.text, pinned) if tracker else (None, None)
        history.add(int(row.end_ms), product)
        said = [*said, row.text][-3:]
        if ask_vlm(score, pinned, bool(claims), int(row.end_ms), asked):
            asked = int(row.end_ms)
            asks.append({"v": 1, "session_id": session_id, "utterance_id": row.utterance_id, "t_ms": int(row.t_ms),
                         "end_ms": asked, "speech": said, "tracker": product, "confidence": score,
                         "emitted_ms": int(row.emitted_ms), "asked_ms": now})
        for c in claims:
            digest = hashlib.sha1(f"{row.utterance_id}:{c.start}:{c.end}:{c.aspect}".encode()).hexdigest()[:16]
            out.append({"v": 1, "claim_id": digest, "session_id": session_id, "utterance_id": row.utterance_id,
                        "t_ms": row.t_ms, "start_ms": row.start_ms, "end_ms": row.end_ms, "word_start": c.start,
                        "word_end": c.end, "text": c.text, "aspect": c.aspect, "risk": c.risk,
                        "risk_score": c.risk_score, "product": product, "product_score": score, "pinned": pinned,
                        "emitted_ms": row.emitted_ms, "transcribed_ms": row.transcribed_ms, "claimed_ms": now})
    return out, {"belief": tracker.belief.tolist() if tracker else None, "pins": pins.changes, "recent": recent,
                 "products": history.changes, "said": said, "asked": asked}, asks


def signals_of(session_id: str, rows: pd.DataFrame, products: list | None) -> list[dict]:
    """T5: each new comment with its intent and the product being presented when it came. The intent comes from
    the ViSoBERT classifier in this worker (Embedded), with the rules' complaints kept, when its model is mounted,
    else from the rules alone."""
    from liveclaim.t5 import ProductHistory, intent_of, mask_mentions, product_at, shared_classifier

    history = ProductHistory(products)
    comments = rows[rows["comment_id"].notna() & rows["text"].notna()].sort_values("t_ms")
    texts = list(comments["text"])
    if texts and os.path.exists(f"{T5_MODEL}/t5.json"):
        intents = shared_classifier(T5_MODEL).classify([mask_mentions(t) for t in texts])
    else:
        intents = [intent_of(t) for t in texts]
    now = int(time.time() * 1000)
    return [{"v": 1, "comment_id": c.comment_id, "session_id": session_id, "t_ms": int(c.t_ms), "text": c.text,
             "intent": intent, "product": product_at(history, int(c.t_ms)), "emitted_ms": int(c.emitted_ms),
             "signaled_ms": now} for c, intent in zip(comments.itertuples(index=False), intents, strict=True)]


def session_claims(key: tuple, frames: Iterator[pd.DataFrame], state: GroupState) -> Iterator[pd.DataFrame]:
    if state.hasTimedOut:
        state.remove()
        return
    out, saved, _ = claims_of(key[0], pd.concat(list(frames)), json.loads(state.get[0]) if state.exists else {})
    state.update((json.dumps(saved, ensure_ascii=False),))
    state.setTimeoutDuration(SESSION_IDLE_MS)
    if out:
        yield pd.DataFrame(out, columns=CLAIM.fieldNames())


def clean(value):
    """JSON-safe value of a pandas cell: NaN is null, numpy scalars are Python numbers."""
    if isinstance(value, float) and math.isnan(value):
        return None
    return value.item() if hasattr(value, "item") else value


def alerts_of(session_id: str, claims: list[dict], saved: dict | None,
              signals: list[dict] = ()) -> tuple[list[tuple], dict]:
    """A verdict for each claim, the signal of each comment, and the alerts they fire, as (topic, key, value) rows."""
    from liveclaim.alerts import AlertRules, judge

    rules = AlertRules(saved)
    now = int(time.time() * 1000)
    out = []
    for record in sorted(claims, key=lambda c: c["end_ms"]):
        verdict = judge(record)
        out.append(("lc.verdict", session_id, json.dumps({**verdict, "judged_ms": now}, ensure_ascii=False)))
        out += [("lc.alert", session_id, json.dumps({**alert, "created_ms": now}, ensure_ascii=False))
                for alert in rules.on_claim(verdict)]
    for s in signals:
        out.append(("lc.signal", session_id, json.dumps(s, ensure_ascii=False)))
        out += [("lc.alert", session_id, json.dumps({**alert, "created_ms": now}, ensure_ascii=False))
                for alert in rules.on_signal(s)]
    return out, rules.state()


def session_alerts(key: tuple, frames: Iterator[pd.DataFrame], state: GroupState) -> Iterator[pd.DataFrame]:
    """Q3. Rows go to their topic through the `topic` column."""
    if state.hasTimedOut:
        state.remove()
        return
    claims = [{k: clean(v) for k, v in r.items()} for r in pd.concat(list(frames)).to_dict("records")]
    out, saved = alerts_of(key[0], claims, json.loads(state.get[0]) if state.exists else None)
    state.update((json.dumps(saved, ensure_ascii=False),))
    state.setTimeoutDuration(SESSION_IDLE_MS)
    if out:
        yield pd.DataFrame(out, columns=["topic", "key", "value"])


def session_flow(key: tuple, frames: Iterator[pd.DataFrame], state: GroupState) -> Iterator[pd.DataFrame]:
    """Q2 and Q3 fused: claims, verdicts and alerts of a session in one stateful step, without the hop through
    lc.claim. The same functions as the two queries; the claims still go to lc.claim for the lake and readers."""
    if state.hasTimedOut:
        state.remove()
        return
    saved = json.loads(state.get[0]) if state.exists else {}
    rows = pd.concat(list(frames))
    claims, tracking, asks = claims_of(key[0], rows, saved.get("claims", {}))
    claims = [{k: clean(v) for k, v in c.items()} for c in claims]
    out = [("lc.claim", key[0], json.dumps(c, ensure_ascii=False)) for c in claims]
    out += [("lc.vision_request", key[0], json.dumps(a, ensure_ascii=False)) for a in asks]
    signals = signals_of(key[0], rows, tracking["products"])
    alerts, rules = alerts_of(key[0], claims, saved.get("rules"), signals)
    state.update((json.dumps({"claims": tracking, "rules": rules}, ensure_ascii=False),))
    state.setTimeoutDuration(SESSION_IDLE_MS)
    if out or alerts:
        yield pd.DataFrame(out + alerts, columns=["topic", "key", "value"])


def read_topic(spark: SparkSession, topic: str, schema: T.StructType):
    raw = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", KAFKA).option("subscribe", topic)
           .option("startingOffsets", "latest").option("failOnDataLoss", "false")
           .option("kafka.fetch.max.wait.ms", FETCH_WAIT_MS).load())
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


def q23(spark: SparkSession):
    routed = T.StructType([T.StructField(n, T.StringType()) for n in ("topic", "key", "value")])
    rows = (read_topic(spark, "lc.transcript,lc.shopping,lc.comment,lc.vision", SESSION_EVENT).groupBy("session_id")
            .applyInPandasWithState(session_flow, routed, SESSION_STATE, "append",
                                    GroupStateTimeout.ProcessingTimeTimeout))
    return (rows.writeStream.format("kafka").option("kafka.bootstrap.servers", KAFKA)
            .option("checkpointLocation", f"{CHECKPOINTS}/q23_flow").queryName("q23_flow")
            .trigger(processingTime="2 seconds").start())


def q0(spark: SparkSession):
    import q0_ingest
    return q0_ingest.start(spark)


QUERIES = {"q0": q0, "q1": q1, "q2": q2, "q3": q3, "q23": q23}


class ProgressLog(StreamingQueryListener):
    """Appends every micro-batch's progress (durations, input rows, state) as a JSON line, for benchmarks."""

    def __init__(self, path: str):
        self.path = path

    def onQueryStarted(self, event):
        pass

    def onQueryProgress(self, event):
        with open(self.path, "a") as f:
            f.write(event.progress.json.replace("\n", "") + "\n")

    def onQueryIdle(self, event):
        pass

    def onQueryTerminated(self, event):
        pass


if __name__ == "__main__":
    session = SparkSession.builder.appName("liveclaim-pipeline").getOrCreate()
    session.sparkContext.setLogLevel("WARN")
    if os.environ.get("PROGRESS_LOG"):
        session.streams.addListener(ProgressLog(os.environ["PROGRESS_LOG"]))
    for name in sys.argv[1:]:
        session.sparkContext.setLocalProperty("spark.scheduler.pool", name)
        QUERIES[name](session)
    session.streams.awaitAnyTermination()
