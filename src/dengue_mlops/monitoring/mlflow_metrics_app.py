from __future__ import annotations

import json
import os
import time
from typing import Any

from fastapi import Request, Response
from mlflow.pyfunc import scoring_server

from dengue_mlops.monitoring.metrics_exporter import metrics

MODEL_PATH = os.getenv("MLFLOW_MODEL_PATH", "/opt/ml/model")


def _extract_feature_rows(raw_body: bytes) -> list[list[float]]:
    if not raw_body:
        return []
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return []

    if not isinstance(payload, dict):
        return []

    raw_rows: Any = None
    if "inputs" in payload:
        raw_rows = payload["inputs"]
    elif "dataframe_split" in payload and isinstance(payload["dataframe_split"], dict):
        raw_rows = payload["dataframe_split"].get("data")
    elif "instances" in payload:
        raw_rows = payload["instances"]
    elif "dataframe_records" in payload and isinstance(payload["dataframe_records"], list):
        return [
            [float(v) for v in rec.values() if isinstance(v, (int, float))]
            for rec in payload["dataframe_records"]
            if isinstance(rec, dict)
        ]

    if not isinstance(raw_rows, list):
        return []
    if raw_rows and isinstance(raw_rows[0], (int, float)):
        return [[float(v) for v in raw_rows]]
    return [[float(v) for v in row] for row in raw_rows if isinstance(row, list)]


def _extract_predictions(raw_body: bytes) -> list[float]:
    if not raw_body:
        return []
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return []
    if isinstance(payload, dict) and isinstance(payload.get("predictions"), list):
        return [float(v) for v in payload["predictions"] if isinstance(v, (int, float))]
    if isinstance(payload, list):
        return [float(v) for v in payload if isinstance(v, (int, float))]
    return []


def create_app():
    pyfunc_model = scoring_server.load_model_with_mlflow_config(MODEL_PATH)
    mlflow_app = scoring_server.init(pyfunc_model)

    @mlflow_app.middleware("http")
    async def prometheus_observability_middleware(request: Request, call_next):
        if request.url.path != "/invocations":
            return await call_next(request)

        raw_req = await request.body()

        # Re-inject request body so FastAPI handler downstream can read it again
        async def receive():
            return {"type": "http.request", "body": raw_req, "more_body": False}

        request._receive = receive
        feature_rows = _extract_feature_rows(raw_req)

        start = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - start

        if response.status_code >= 400:
            metrics.record_error()
            return response

        body_chunks = [chunk async for chunk in response.body_iterator]
        raw_resp = b"".join(body_chunks)
        predictions = _extract_predictions(raw_resp)
        if predictions:
            metrics.record_inference_batch(
                duration=duration, features_batch=feature_rows, predictions=predictions
            )

        headers = dict(response.headers)
        headers["content-length"] = str(len(raw_resp))
        return Response(
            content=raw_resp,
            status_code=response.status_code,
            headers=headers,
            media_type=response.media_type,
        )

    @mlflow_app.get("/metrics")
    def get_metrics() -> Response:
        return Response(
            content=metrics.generate_metrics_text(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    return mlflow_app


app = create_app()
