"""T1 ASR service (docs/04-he-thong.md §6): FastAPI over one sherpa-onnx Zipformer recognizer.

    POST /transcribe  {"items": [{"utterance_id": ..., "session_id": ..., "audio_path": "hdfs://..."}]}
    GET  /health, /metrics

Stateless apart from caches, so it scales out behind a load balancer. Kafka only carries paths
(claim-check), so the service reads each clip from HDFS over WebHDFS. One recognizer serves every
session: hotwords are set per stream, from the session's catalog (measured 07/11/2026: no state leaks
between streams and decoding time is unchanged). A clip that cannot be read comes back with "error"
instead of failing the batch.

A request carries a batch but each stream is decoded on its own. Measured on 07/11/2026: decoding in a batch of
16 is slower (real-time factor 0.048 against 0.027, padding to the longest clip), no more accurate, and changes
the text of 32 utterances out of 48, because int8 activations are scaled per batch. Replayed audio must give the
same text, or claims would get new ids (docs/04-he-thong.md §1, principle 4).

Streams are decoded concurrently on a bounded pool of ASR_WORKERS threads, one ONNX thread each: the recognizer
is safe to share (64 utterances, identical text) and four at once ran 40 times faster than real time against 18
one after another. The first version decoded under a lock, and at 16 replayed sessions Spark sat waiting on it.
"""

from __future__ import annotations

import io
import json
import os
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests
import soundfile as sf
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from liveclaim.services.hotwords import catalog_hotwords

SAMPLE_RATE = 16000
HDFS_RAW = "hdfs://namenode:8020/liveclaim/raw"
HOTWORDS_TTL_S = 300  # live catalogs grow during a session
FETCH_THREADS = 8


class Item(BaseModel):
    utterance_id: str
    session_id: str
    audio_path: str


class Batch(BaseModel):
    items: list[Item]


def webhdfs_url(path: str, base: str) -> str:
    return f"{base}/webhdfs/v1{urlparse(path).path}?op=OPEN&user.name=root"


class HdfsReader:
    def __init__(self, base: str):
        self.base = base
        self.http = requests.Session()

    def __call__(self, path: str) -> bytes:
        res = self.http.get(webhdfs_url(path, self.base), timeout=30)
        res.raise_for_status()
        return res.content


class Transcriber:
    """Batches utterances through a recognizer; `read` returns the bytes of an HDFS path."""

    def __init__(self, recognizer, read: Callable[[str], bytes], clock: Callable[[], float] = time.time, workers: int = 4):
        self.recognizer = recognizer
        self.read = read
        self.clock = clock
        self.pool = ThreadPoolExecutor(FETCH_THREADS)
        self.decoder = ThreadPoolExecutor(workers)  # bounds the cores ASR takes, across all requests
        self.hotwords: dict[str, tuple[float, str]] = {}
        self.counters: Counter = Counter()

    def session_hotwords(self, session_id: str) -> str:
        """Phrases separated by "/", as sherpa-onnx expects; empty without a catalog."""
        cached = self.hotwords.get(session_id)
        if cached and cached[0] > self.clock():
            return cached[1]
        try:
            catalog = json.loads(self.read(f"{HDFS_RAW}/{session_id}/catalog.json"))
            value = "/".join(catalog_hotwords(catalog))
        except Exception:
            value = ""
        self.hotwords[session_id] = (self.clock() + HOTWORDS_TTL_S, value)
        return value

    def load(self, item: Item) -> np.ndarray:
        audio, rate = sf.read(io.BytesIO(self.read(item.audio_path)), dtype="float32")
        if rate != SAMPLE_RATE:
            raise ValueError(f"sample rate {rate}")
        return audio

    def transcribe(self, items: list[Item]) -> list[dict]:
        results: list[dict] = [{"utterance_id": i.utterance_id} for i in items]
        loaded = list(self.pool.map(self._try_load, items))
        streams, targets = [], []
        for item, audio, result in zip(items, loaded, results, strict=True):
            if isinstance(audio, Exception):
                result["error"] = repr(audio)[:200]
                self.counters["errors"] += 1
                continue
            words = self.session_hotwords(item.session_id)
            stream = self.recognizer.create_stream(words) if words else self.recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, audio)
            streams.append(stream)
            targets.append(result)
            result["audio_s"] = round(len(audio) / SAMPLE_RATE, 3)
        started = time.perf_counter()
        list(self.decoder.map(self.recognizer.decode_stream, streams))
        self.counters["decode_ms"] += int((time.perf_counter() - started) * 1000)
        for stream, result in zip(streams, targets, strict=True):
            result["text"] = stream.result.text
            self.counters["audio_ms"] += int(result["audio_s"] * 1000)
        self.counters["utterances"] += len(streams)
        self.counters["requests"] += 1
        return results

    def _try_load(self, item: Item) -> np.ndarray | Exception:
        try:
            return self.load(item)
        except Exception as e:
            return e


def load_recognizer(model_dir: Path, threads: int, score: float):
    import sherpa_onnx

    def pick(prefix: str) -> str:
        files = sorted(model_dir.glob(f"{prefix}*.int8.onnx")) or sorted(model_dir.glob(f"{prefix}*.onnx"))
        return str(files[0])

    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=pick("encoder"), decoder=pick("decoder"), joiner=pick("joiner"), tokens=str(model_dir / "tokens.txt"),
        num_threads=threads, sample_rate=SAMPLE_RATE, feature_dim=80, decoding_method="modified_beam_search",
        max_active_paths=4, hotwords_score=score, modeling_unit="bpe", bpe_vocab=str(model_dir / "bpe.vocab"))


def create_app(transcriber: Transcriber | None = None) -> FastAPI:
    state: dict[str, Transcriber] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["t"] = transcriber or Transcriber(
            load_recognizer(Path(os.environ.get("ASR_MODEL_DIR", "/models/sherpa-onnx-zipformer-vi-int8-2025-04-20")),
                            int(os.environ.get("ASR_THREADS", "1")),
                            float(os.environ.get("ASR_HOTWORDS_SCORE", "3.0"))),
            HdfsReader(os.environ.get("WEBHDFS_URL", "http://namenode:9870")),
            workers=int(os.environ.get("ASR_WORKERS", "4")))
        yield

    app = FastAPI(title="LiveClaim ASR", lifespan=lifespan)

    @app.post("/transcribe")
    def transcribe(batch: Batch) -> dict:
        return {"items": state["t"].transcribe(batch.items)}

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return "".join(f"asr_{k}_total {v}\n" for k, v in sorted(state["t"].counters.items()))

    return app


app = create_app()
