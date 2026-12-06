from __future__ import annotations

import sys
from pathlib import Path

import pytest

from dengue_mlops.modeling.models import BaselineLagModel
from dengue_mlops.modeling.registry import load_champion, register_champion
from dengue_mlops.serving.app import (
    get_continual_status,
    get_metrics_exposition,
    health_check,
    list_provinces,
    predict_batch,
    predict_single,
    reload_champion_model,
    serve_console_ui,
    submit_feedback,
)
from dengue_mlops.serving.schemas import (
    BatchPredictionRequest,
    DenguePredictionRequest,
    FeedbackRequest,
)


def _setup_champion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app_mod = sys.modules["dengue_mlops.serving.app"]
    monkeypatch.setattr(app_mod, "load_champion", lambda: load_champion(registry_dir=tmp_path))

    model = BaselineLagModel(lag_idx=0)
    register_champion(
        model=model,
        version="1.0.0",
        metrics={"rmse": 10.0, "mae": 8.0, "r2": 0.95},
        feature_names=["cases_lag_1"],
        registry_dir=tmp_path,
        checkpoints_dir=tmp_path / "checkpoints",
    )
    loaded_model, loaded_meta = load_champion(registry_dir=tmp_path)
    monkeypatch.setattr(app_mod, "champion_model", loaded_model)
    monkeypatch.setattr(app_mod, "champion_metadata", loaded_meta)


def test_health_check_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_champion(tmp_path, monkeypatch)
    resp = health_check()
    assert resp.status in ("healthy", "degraded")
    assert resp.timestamp != ""


def test_predict_single_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_champion(tmp_path, monkeypatch)
    req = DenguePredictionRequest(province="JAWA BARAT", year=2026, week=10, cases_lag_1=500.0)

    resp = predict_single(req)
    assert resp.province == "JAWA BARAT"
    assert resp.year == 2026
    assert resp.week == 10
    assert resp.predicted_cases == 500.0
    assert resp.inference_time_ms >= 0.0


def test_predict_batch_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_champion(tmp_path, monkeypatch)
    batch = BatchPredictionRequest(
        items=[
            DenguePredictionRequest(province="JAWA BARAT", year=2026, week=1, cases_lag_1=300.0),
            DenguePredictionRequest(province="JAWA TIMUR", year=2026, week=1, cases_lag_1=250.0),
        ]
    )
    resp = predict_batch(batch)
    assert resp.total_processed == 2
    assert len(resp.predictions) == 2
    assert resp.predictions[0].predicted_cases == 300.0
    assert resp.predictions[1].predicted_cases == 250.0


def test_feedback_and_metrics_endpoints() -> None:
    fb = FeedbackRequest(
        province="JAWA BARAT", year=2026, week=1, predicted_cases=300.0, actual_cases=310.0
    )
    fb_resp = submit_feedback(fb)
    assert fb_resp["status"] == "RECORDED"

    metrics_resp = get_metrics_exposition()
    assert metrics_resp.status_code == 200
    assert b"dengue_prediction_requests_total" in metrics_resp.body


def test_provinces_and_console_ui_endpoints() -> None:
    provinces = list_provinces()
    assert len(provinces) == 38
    assert any(p["province"] == "JAWA BARAT" for p in provinces)

    ui_resp = serve_console_ui()
    assert ui_resp.status_code == 200
    assert Path(ui_resp.path).exists()


def test_model_reload_and_continual_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_champion(tmp_path, monkeypatch)
    reload_resp = reload_champion_model()
    assert reload_resp["status"] == "RELOADED"
    assert reload_resp["version"] == "1.0.0"

    monkeypatch.setenv("CONTINUAL_REPORT_PATH", str(tmp_path / "missing_report.json"))
    status_resp = get_continual_status()
    assert status_resp["action"] == "NOT_RUN_YET"
