from __future__ import annotations

import os
import socket
import time
from collections import deque
from collections.abc import Sequence
from typing import Any

from dengue_mlops.monitoring.drift import DriftDetector, calculate_psi

LATENCY_BUCKETS: tuple[float, ...] = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)


def _read_process_stats() -> tuple[int, int, float]:
    """Return (rss_bytes, vsize_bytes, cpu_seconds_total) using Linux procfs/os.times."""
    rss_bytes = 0
    vsize_bytes = 0
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        with open("/proc/self/statm", encoding="utf-8") as f:
            parts = f.read().split()
        if len(parts) >= 2:
            vsize_bytes = int(parts[0]) * page_size
            rss_bytes = int(parts[1]) * page_size
    except OSError:
        pass

    t = os.times()
    cpu_seconds = float(t.user + t.system)
    return rss_bytes, vsize_bytes, cpu_seconds


class PrometheusMetrics:
    def __init__(
        self,
        reference_window_size: int = 25,
        current_window_size: int = 25,
        psi_threshold: float = 0.20,
    ) -> None:
        self.request_count = 0
        self.error_count = 0
        self.request_latencies: deque[float] = deque(maxlen=500)
        self.latency_sum = 0.0
        self.latency_bucket_counts: list[int] = [0] * (len(LATENCY_BUCKETS) + 1)

        self.prediction_sum = 0.0
        self.prediction_count = 0
        self.prediction_max = 0.0
        self.last_predicted_cases = 0.0

        self.drift_score = 0.0
        self.prediction_drift_score = 0.0
        self.rolling_mae = 0.0

        self.reference_window_size = reference_window_size
        self.current_window_size = current_window_size
        self.drift_detector = DriftDetector(psi_threshold=psi_threshold)
        self._ref_features: list[list[float]] = []
        self._cur_features: deque[list[float]] = deque(maxlen=current_window_size)
        self._ref_predictions: list[float] = []
        self._cur_predictions: deque[float] = deque(maxlen=current_window_size)
        self._start_time = time.time()
        self._replica_id = socket.gethostname()

    def record_request(self, duration: float, predicted_cases: float) -> None:
        self.request_count += 1
        self.request_latencies.append(duration)
        self.latency_sum += duration
        for idx, bound in enumerate(LATENCY_BUCKETS):
            if duration <= bound:
                self.latency_bucket_counts[idx] += 1
        self.latency_bucket_counts[-1] += 1

        pred_val = float(predicted_cases)
        self.last_predicted_cases = pred_val
        self.prediction_sum += pred_val
        self.prediction_count += 1
        self.prediction_max = max(self.prediction_max, pred_val)

    def record_error(self) -> None:
        self.error_count += 1

    def record_inference_batch(
        self,
        duration: float,
        features_batch: Sequence[Sequence[float]],
        predictions: Sequence[float],
    ) -> None:
        n_preds = max(1, len(predictions))
        per_item_duration = duration / n_preds
        for pred in predictions:
            self.record_request(duration=per_item_duration, predicted_cases=float(pred))

        for row, pred in zip(features_batch, predictions, strict=False):
            float_row = [float(v) for v in row]
            float_pred = float(pred)
            if len(self._ref_features) < self.reference_window_size:
                self._ref_features.append(float_row)
                self._ref_predictions.append(float_pred)
            else:
                self._cur_features.append(float_row)
                self._cur_predictions.append(float_pred)

        if len(self._ref_features) >= 5 and len(self._cur_features) >= 5:
            num_cols = min(len(self._ref_features[0]), len(self._cur_features[0]))
            feature_names = [f"f_{i}" for i in range(num_cols)]
            drift_res = self.drift_detector.compute_feature_drift(
                reference_data=self._ref_features,
                current_data=list(self._cur_features),
                feature_names=feature_names,
            )
            self.drift_score = float(drift_res.get("max_psi", 0.0))
            self.prediction_drift_score = calculate_psi(
                self._ref_predictions, list(self._cur_predictions)
            )

    def update_drift(self, psi_score: float) -> None:
        self.drift_score = psi_score

    def update_mae(self, mae_score: float) -> None:
        self.rolling_mae = mae_score

    def generate_metrics_text(self) -> str:
        avg_latency = (
            sum(self.request_latencies) / len(self.request_latencies)
            if self.request_latencies
            else 0.0
        )
        avg_prediction = (
            self.prediction_sum / self.prediction_count if self.prediction_count > 0 else 0.0
        )
        rss_bytes, vsize_bytes, cpu_seconds = _read_process_stats()
        uptime_seconds = max(0.0, time.time() - self._start_time)

        lines = [
            "# HELP dengue_prediction_requests_total Total number of prediction requests processed",
            "# TYPE dengue_prediction_requests_total counter",
            f"dengue_prediction_requests_total {self.request_count}",
            "",
            "# HELP dengue_prediction_errors_total Total number of failed prediction requests",
            "# TYPE dengue_prediction_errors_total counter",
            f"dengue_prediction_errors_total {self.error_count}",
            "",
            "# HELP dengue_prediction_duration_seconds Average prediction latency in seconds",
            "# TYPE dengue_prediction_duration_seconds gauge",
            f"dengue_prediction_duration_seconds {round(avg_latency, 6)}",
            "",
            "# HELP dengue_prediction_latency_seconds Prediction inference latency histogram",
            "# TYPE dengue_prediction_latency_seconds histogram",
        ]
        for idx, bound in enumerate(LATENCY_BUCKETS):
            lines.append(
                f'dengue_prediction_latency_seconds_bucket{{le="{bound}"}} '
                f"{self.latency_bucket_counts[idx]}"
            )
        lines.extend(
            [
                f'dengue_prediction_latency_seconds_bucket{{le="+Inf"}} {self.latency_bucket_counts[-1]}',
                f"dengue_prediction_latency_seconds_sum {round(self.latency_sum, 6)}",
                f"dengue_prediction_latency_seconds_count {self.request_count}",
                "",
                "# HELP dengue_feature_drift_psi Current maximum Population Stability Index drift score",
                "# TYPE dengue_feature_drift_psi gauge",
                f"dengue_feature_drift_psi {self.drift_score}",
                "",
                "# HELP dengue_prediction_drift_psi PSI drift score of predicted caseload distribution",
                "# TYPE dengue_prediction_drift_psi gauge",
                f"dengue_prediction_drift_psi {self.prediction_drift_score}",
                "",
                "# HELP dengue_model_mae_rolling Current rolling MAE against ground truth",
                "# TYPE dengue_model_mae_rolling gauge",
                f"dengue_model_mae_rolling {self.rolling_mae}",
                "",
                "# HELP dengue_last_prediction_cases Most recent forecasted dengue caseload",
                "# TYPE dengue_last_prediction_cases gauge",
                f"dengue_last_prediction_cases {round(self.last_predicted_cases, 4)}",
                "",
                "# HELP dengue_prediction_cases_avg Running mean of forecasted dengue caseload",
                "# TYPE dengue_prediction_cases_avg gauge",
                f"dengue_prediction_cases_avg {round(avg_prediction, 4)}",
                "",
                "# HELP dengue_prediction_cases_max Maximum forecasted dengue caseload observed",
                "# TYPE dengue_prediction_cases_max gauge",
                f"dengue_prediction_cases_max {round(self.prediction_max, 4)}",
                "",
                "# HELP process_resident_memory_bytes Resident memory size in bytes",
                "# TYPE process_resident_memory_bytes gauge",
                f"process_resident_memory_bytes {rss_bytes}",
                "",
                "# HELP process_virtual_memory_bytes Virtual memory size in bytes",
                "# TYPE process_virtual_memory_bytes gauge",
                f"process_virtual_memory_bytes {vsize_bytes}",
                "",
                "# HELP process_cpu_seconds_total Total user and system CPU time spent in seconds",
                "# TYPE process_cpu_seconds_total counter",
                f"process_cpu_seconds_total {round(cpu_seconds, 6)}",
                "",
                "# HELP process_uptime_seconds Container process uptime in seconds",
                "# TYPE process_uptime_seconds gauge",
                f"process_uptime_seconds {round(uptime_seconds, 2)}",
                "",
                "# HELP dengue_replica_info Static metadata identifying the serving replica",
                "# TYPE dengue_replica_info gauge",
                f'dengue_replica_info{{replica="{self._replica_id}"}} 1',
                "",
            ]
        )
        return "\n".join(lines)

    def snapshot(self) -> dict[str, Any]:
        return {
            "requests_total": self.request_count,
            "errors_total": self.error_count,
            "feature_drift_psi": self.drift_score,
            "prediction_drift_psi": self.prediction_drift_score,
            "rolling_mae": self.rolling_mae,
            "last_predicted_cases": self.last_predicted_cases,
            "replica": self._replica_id,
        }


# Global singleton
metrics = PrometheusMetrics()
