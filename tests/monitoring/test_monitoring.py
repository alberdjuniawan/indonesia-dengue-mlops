from __future__ import annotations

import csv
import math
from pathlib import Path

from dengue_mlops.features.pipeline import FEATURE_COLUMNS
from dengue_mlops.monitoring.continual import (
    evaluate_champion_challenger,
    evaluate_drift_and_triggers,
)
from dengue_mlops.monitoring.drift import DriftDetector, calculate_psi
from dengue_mlops.monitoring.metrics_exporter import PrometheusMetrics
from dengue_mlops.monitoring.performance import PerformanceMonitor


def test_calculate_psi_identical_distributions() -> None:
    data = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    score = calculate_psi(data, data)
    assert score == 0.0


def test_drift_detector() -> None:
    ref = [[10.0, 20.0], [15.0, 25.0], [20.0, 30.0]]
    cur = [[100.0, 200.0], [150.0, 250.0], [200.0, 300.0]]

    detector = DriftDetector(psi_threshold=0.20)
    report = detector.compute_feature_drift(ref, cur, ["f1", "f2"])

    assert report["status"] == "COMPLETED"
    assert report["drift_detected"] is True
    assert "f1" in report["drifted_features"]


def test_performance_monitor_alert() -> None:
    monitor = PerformanceMonitor(window_size=10, error_threshold=0.20)
    monitor.baseline_mae = 10.0

    # Low error
    for _ in range(5):
        monitor.record_feedback(actual=100.0, prediction=102.0)
    m = monitor.get_metrics()
    assert m["alert_triggered"] is False

    # High error exceeding threshold
    for _ in range(10):
        monitor.record_feedback(actual=100.0, prediction=150.0)
    m2 = monitor.get_metrics()
    assert m2["alert_triggered"] is True


def test_prometheus_metrics() -> None:
    prom = PrometheusMetrics()
    prom.record_request(duration=0.012, predicted_cases=250.0)
    prom.update_drift(0.04)
    prom.update_mae(12.5)

    text = prom.generate_metrics_text()
    assert "dengue_prediction_requests_total 1" in text
    assert "dengue_feature_drift_psi 0.04" in text
    assert "dengue_model_mae_rolling 12.5" in text


def test_prometheus_histogram_and_live_drift_tracking() -> None:
    prom = PrometheusMetrics(reference_window_size=6, current_window_size=6, psi_threshold=0.20)
    ref_rows = [[50.0 + i, 26.0, 80.0] for i in range(6)]
    prom.record_inference_batch(duration=0.015, features_batch=ref_rows, predictions=[60.0] * 6)
    assert prom.drift_score == 0.0

    drifted_rows = [[500.0 + i * 10, 32.0, 95.0] for i in range(6)]
    prom.record_inference_batch(
        duration=0.025, features_batch=drifted_rows, predictions=[420.0] * 6
    )
    assert prom.drift_score >= 0.20
    assert prom.prediction_drift_score >= 0.20

    text = prom.generate_metrics_text()
    assert "dengue_prediction_requests_total 12" in text
    assert "dengue_prediction_latency_seconds_bucket" in text
    assert "process_resident_memory_bytes" in text
    assert "process_cpu_seconds_total" in text


def test_champion_challenger_gate_approval_and_rollback() -> None:
    incumbent = {"mae": 13.7, "rmse": 29.2, "r2": 0.965, "wape": 14.0}
    better_challenger = {"mae": 13.4, "rmse": 28.5, "r2": 0.968, "wape": 13.6}
    regressed_challenger = {"mae": 15.1, "rmse": 31.0, "r2": 0.955, "wape": 15.2}

    ok = evaluate_champion_challenger(incumbent, better_challenger)
    assert ok["approved"] is True
    assert ok["mae_delta"] < 0

    rejected = evaluate_champion_challenger(
        incumbent, regressed_challenger, max_mae_regression=0.25
    )
    assert rejected["approved"] is False
    assert any("regressed" in reason for reason in rejected["reasons"])


def test_evaluate_drift_and_triggers_force_flag(tmp_path: Path) -> None:
    features_file = tmp_path / "features.csv"
    fieldnames = ["province", "year", "week", "target_cases", *FEATURE_COLUMNS]
    with features_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for year in (2024, 2026):
            for week in (40, 41, 42, 43):
                angle = 2.0 * math.pi * week / 52.0
                for idx in range(10):
                    row: dict[str, object] = {
                        "province": f"Province-{idx}",
                        "year": year,
                        "week": week,
                        "target_cases": 50.0 + idx,
                    }
                    for col in FEATURE_COLUMNS:
                        if col == "sin_week":
                            row[col] = math.sin(angle)
                        elif col == "cos_week":
                            row[col] = math.cos(angle)
                        elif col == "population":
                            row[col] = 5_000_000.0 + idx * 100_000.0
                        else:
                            row[col] = 25.0 + idx + (week - 40) * 0.5
                    writer.writerow(row)

    res = evaluate_drift_and_triggers(features_path=features_file, force=True)
    assert res["should_retrain"] is True
    assert "manual_force" in res["trigger_reasons"]
    assert "max_psi" in res["covariate_drift"]
    assert "prediction_psi" in res["prediction_drift"]


def test_continual_pipeline_automated_ingestion_none_mode() -> None:
    from scripts.continual_pipeline import run_automated_ingestion

    rep = run_automated_ingestion(source_mode="none")
    assert rep["source_mode"] == "none"
    assert rep["skdr"] == "skipped"


def test_has_pending_skdr_pdfs_and_csv_max_period(tmp_path: Path) -> None:
    from scripts.continual_pipeline import _csv_max_period, _has_pending_skdr_pdfs

    raw_dir = tmp_path / "skdr" / "2026"
    raw_dir.mkdir(parents=True)
    (raw_dir / "M12_2026.pdf").write_bytes(b"%PDF-1.4")
    (raw_dir / "M14_2026.pdf").write_bytes(b"%PDF-1.4")

    dengue_csv = tmp_path / "dengue.csv"
    dengue_csv.write_text("year,week,province,cases\n2026,12,ACEH,40\n", encoding="utf-8")
    report_csv = tmp_path / "report.csv"
    report_csv.write_text("year,week,status\n2026,12,VALID\n2026,14,ERROR\n", encoding="utf-8")

    assert _csv_max_period(dengue_csv) == (2026, 12)
    assert (
        _has_pending_skdr_pdfs(
            raw_dir=tmp_path / "skdr", dengue_csv=dengue_csv, report_csv=report_csv
        )
        is True
    )

    dengue_csv.write_text(
        "year,week,province,cases\n2026,12,ACEH,40\n2026,14,ACEH,45\n", encoding="utf-8"
    )
    assert (
        _has_pending_skdr_pdfs(
            raw_dir=tmp_path / "skdr", dengue_csv=dengue_csv, report_csv=report_csv
        )
        is False
    )
