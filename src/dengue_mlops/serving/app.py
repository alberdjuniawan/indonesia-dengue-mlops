from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from dengue_mlops.modeling.models import BaseModel
from dengue_mlops.modeling.registry import load_champion
from dengue_mlops.monitoring.drift import DriftDetector
from dengue_mlops.monitoring.metrics_exporter import metrics
from dengue_mlops.monitoring.performance import PerformanceMonitor

from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    DenguePredictionRequest,
    DenguePredictionResponse,
    FeedbackRequest,
    HealthResponse,
    ModelInfoResponse,
)

champion_model: BaseModel | None = None
champion_metadata: dict[str, Any] = {}
performance_monitor = PerformanceMonitor()
drift_detector = DriftDetector()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global champion_model, champion_metadata
    try:
        champion_model, champion_metadata = load_champion()
        print(f"Loaded Champion Model {champion_metadata.get('model_name')}")
    except (FileNotFoundError, ValueError, KeyError) as e:
        print(f"Notice: Model could not be loaded at startup ({e})")
        champion_model = None
        champion_metadata = {}
    yield


STATIC_DIR = Path(__file__).resolve().parent / "static"
PROVINCE_BASELINES_PATH = Path(
    os.getenv("PROVINCE_BASELINES_PATH", "config/province_baselines.json")
)

app = FastAPI(
    title="Indonesia Dengue Forecast API",
    description="Production ML Serving System for Dengue Epidemiological Forecasting",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


DEFAULT_FEATURE_ORDER: list[str] = [
    "cases_lag_1",
    "cases_lag_2",
    "cases_lag_3",
    "cases_lag_4",
    "cases_roll_mean_4w",
    "cases_roll_std_4w",
    "incidence_lag_1",
    "incidence_lag_2",
    "temp_mean_lag_1",
    "temp_mean_lag_2",
    "temp_roll_mean_4w",
    "humidity_mean_lag_1",
    "humidity_mean_lag_2",
    "humidity_roll_mean_4w",
    "rainfall_sum_lag_1",
    "rainfall_sum_lag_2",
    "rainfall_roll_sum_4w",
    "wind_speed_lag_1",
    "sin_week",
    "cos_week",
    "population",
]


def _extract_feature_vector(req: DenguePredictionRequest, feature_names: list[str]) -> list[float]:
    req_dict = req.model_dump()
    names = feature_names or DEFAULT_FEATURE_ORDER
    return [float(req_dict.get(f, 0.0)) for f in names]


def _ensure_model_loaded() -> None:
    global champion_model, champion_metadata
    if champion_model is None:
        try:
            champion_model, champion_metadata = load_champion()
        except (FileNotFoundError, ValueError, KeyError):
            raise HTTPException(status_code=503, detail="Champion model is not available.")


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    try:
        _ensure_model_loaded()
    except HTTPException:
        pass
    return HealthResponse(
        status="healthy" if champion_model is not None else "degraded",
        model_loaded=champion_model is not None,
        model_version=champion_metadata.get("version", "unknown"),
        timestamp=datetime.now(UTC).isoformat(),
    )


@app.get("/v1/model/info", response_model=ModelInfoResponse)
def get_model_info() -> ModelInfoResponse:
    _ensure_model_loaded()
    return ModelInfoResponse(
        model_name=champion_metadata.get("model_name", "dengue_model"),
        version=champion_metadata.get("version", "1.0.0"),
        status=champion_metadata.get("status", "CHAMPION"),
        features=champion_metadata.get("features", []),
        metrics=champion_metadata.get("metrics", {}),
        promoted_at=champion_metadata.get("promoted_at", ""),
    )


@app.post("/v1/predict", response_model=DenguePredictionResponse)
def predict_single(request: DenguePredictionRequest) -> DenguePredictionResponse:
    _ensure_model_loaded()

    start_t = time.perf_counter()
    feature_names = champion_metadata.get("features", [])
    features_vec = [_extract_feature_vector(request, feature_names)]

    preds = champion_model.predict(features_vec)
    pred_value = preds[0]
    duration = time.perf_counter() - start_t

    metrics.record_inference_batch(
        duration=duration, features_batch=features_vec, predictions=[pred_value]
    )

    return DenguePredictionResponse(
        province=request.province,
        year=request.year,
        week=request.week,
        predicted_cases=pred_value,
        model_version=champion_metadata.get("version", "1.0.0"),
        inference_time_ms=round(duration * 1000.0, 3),
    )


@app.post("/v1/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(batch_req: BatchPredictionRequest) -> BatchPredictionResponse:
    _ensure_model_loaded()

    start_t = time.perf_counter()
    feature_names = champion_metadata.get("features", [])
    matrix = [_extract_feature_vector(item, feature_names) for item in batch_req.items]

    preds = champion_model.predict(matrix)
    total_duration = time.perf_counter() - start_t

    version = champion_metadata.get("version", "1.0.0")
    per_item_ms = (
        round((total_duration / len(batch_req.items)) * 1000.0, 3) if batch_req.items else 0.0
    )

    responses = [
        DenguePredictionResponse(
            province=item.province,
            year=item.year,
            week=item.week,
            predicted_cases=pred_val,
            model_version=version,
            inference_time_ms=per_item_ms,
        )
        for item, pred_val in zip(batch_req.items, preds, strict=False)
    ]

    metrics.record_inference_batch(
        duration=total_duration, features_batch=matrix, predictions=preds
    )

    return BatchPredictionResponse(
        predictions=responses,
        total_processed=len(responses),
        batch_latency_ms=round(total_duration * 1000.0, 3),
    )


@app.post("/v1/feedback")
def submit_feedback(feedback: FeedbackRequest) -> dict[str, Any]:
    performance_monitor.record_feedback(
        actual=feedback.actual_cases, prediction=feedback.predicted_cases
    )
    current_metrics = performance_monitor.get_metrics()
    metrics.update_mae(current_metrics["rolling_mae"])
    return {"status": "RECORDED", "performance": current_metrics}


@app.get("/v1/monitoring/performance")
def get_performance_stats() -> dict[str, Any]:
    return performance_monitor.get_metrics()


@app.get("/metrics")
def get_metrics_exposition() -> Response:
    content = metrics.generate_metrics_text()
    return Response(content=content, media_type="text/plain; version=0.0.4; charset=utf-8")


@app.get("/v1/mlflow/status")
def get_mlflow_status() -> dict[str, Any]:
    """Query the MLflow tracking server over the Docker network to verify service discovery."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").rstrip("/")
    if not tracking_uri:
        return {
            "mlflow_connected": False,
            "tracking_uri": None,
            "detail": "MLFLOW_TRACKING_URI is not configured.",
            "registered_models": [],
        }

    try:
        resp = httpx.get(f"{tracking_uri}/api/2.0/mlflow/registered-models/search", timeout=5.0)
        resp.raise_for_status()
        payload = resp.json()
        models = [
            {
                "name": m.get("name"),
                "latest_versions": [
                    {"version": v.get("version"), "current_stage": v.get("current_stage")}
                    for v in m.get("latest_versions", [])
                ],
            }
            for m in payload.get("registered_models", [])
        ]
        return {"mlflow_connected": True, "tracking_uri": tracking_uri, "registered_models": models}
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to reach MLflow tracking server at {tracking_uri}: {exc}",
        ) from exc


@app.post("/v1/model/reload")
def reload_champion_model() -> dict[str, Any]:
    """Hot-reload the active champion model from the local registry after continual promotion."""
    global champion_model, champion_metadata
    try:
        champion_model, champion_metadata = load_champion()
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=503, detail=f"Unable to reload champion model: {exc}"
        ) from exc
    return {
        "status": "RELOADED",
        "model_name": champion_metadata.get("model_name"),
        "version": champion_metadata.get("version"),
        "reloaded_at": datetime.now(UTC).isoformat(),
    }


@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in {"/v1/provinces", "/v1/monitoring/continual-status"}:
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


@app.get("/v1/monitoring/continual-status")
def get_continual_status() -> dict[str, Any]:
    """Return the latest scheduled continual learning & multi-signal drift audit report."""
    report_path = Path(
        os.getenv("CONTINUAL_REPORT_PATH", "models/registry/continual_learning_report.json")
    )
    if report_path.exists():
        return json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "action": "NOT_RUN_YET",
        "detail": "Run scripts/continual_pipeline.py or wait for the scheduled weekly cron job.",
    }


@app.get("/v1/provinces")
def list_provinces() -> list[dict[str, Any]]:
    """Return baseline epidemiological & climate feature vectors for all 38 Indonesian provinces."""
    if not PROVINCE_BASELINES_PATH.exists():
        raise HTTPException(status_code=404, detail="Province baseline data not found.")
    return json.loads(PROVINCE_BASELINES_PATH.read_text(encoding="utf-8"))


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def serve_console_ui() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Inference UI is not available.")
    return FileResponse(
        index_path, headers={"Cache-Control": "no-cache, no-store, must-revalidate"}
    )
