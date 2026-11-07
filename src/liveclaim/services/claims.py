"""T2 as a service, for the Embedded vs Served comparison (docs/05-danh-gia.md §3).

The same class and model file as the UDF in Q2: only where it runs changes, so differences in latency, throughput
and isolation come from the deployment. Texts are extracted one by one, as everywhere (docs/04-he-thong.md §10).

    POST /extract {"items": [{"text": ..., "context": [...]}]}
    GET  /health, /metrics
"""

from __future__ import annotations

import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from liveclaim.t2 import shared_extractor


class Item(BaseModel):
    text: str
    context: list[str] = []


class Batch(BaseModel):
    items: list[Item]


def create_app(model=None) -> FastAPI:
    state: dict = {"counters": Counter()}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["model"] = model or shared_extractor(os.environ.get("T2_MODEL", "/models/t2"))
        yield

    app = FastAPI(title="LiveClaim T2", lifespan=lifespan)

    @app.post("/extract")
    def extract(batch: Batch) -> dict:
        started = time.perf_counter()
        out = [[asdict(c) for c in state["model"].extract([(i.text, i.context)])[0]] for i in batch.items]
        state["counters"]["utterances"] += len(batch.items)
        state["counters"]["requests"] += 1
        state["counters"]["inference_ms"] += int((time.perf_counter() - started) * 1000)
        return {"items": out}

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return "".join(f"t2_{k}_total {v}\n" for k, v in sorted(state["counters"].items()))

    return app


app = create_app()
