from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from dengue_mlops.modeling.dataset import load_dataset, split_features
from dengue_mlops.modeling.metrics import calculate_metrics
from dengue_mlops.modeling.registry import load_champion, validate_model_metrics
from dengue_mlops.monitoring.drift import DriftDetector

CONTINUAL_REPORT_PATH = Path("models/registry/continual_learning_report.json")
NON_DRIFT_CALENDAR_FEATURES = frozenset({"sin_week", "cos_week", "population"})


@dataclass(frozen=True)
class DriftPolicy:
    """Thresholds for hybrid multi-signal continual learning triggers."""

    psi_warning_threshold: float = 0.10
    psi_retrain_threshold: float = 0.25
    drifted_feature_fraction_threshold: float = 0.20
    prediction_psi_threshold: float = 0.25
    max_model_age_days: int = 30
    recent_window_rows: int = 456  # 12 weeks * 38 provinces


def _parse_iso_age_days(iso_timestamp: str | None) -> float | None:
    if not iso_timestamp:
        return None
    try:
        dt = datetime.fromisoformat(iso_timestamp)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return max(0.0, (datetime.now(UTC) - dt).total_seconds() / 86400.0)
    except ValueError:
        return None


def fetch_online_performance(api_url: str | None) -> dict[str, Any] | None:
    """Query live FastAPI performance endpoint if available."""
    if not api_url:
        return None
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}/v1/monitoring/performance", timeout=3.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError:
        return None


def evaluate_drift_and_triggers(
    features_path: Path = Path("data/features/features.csv"),
    policy: DriftPolicy | None = None,
    api_url: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Evaluate covariate PSI, prediction drift, online concept drift, and cadence age."""
    if policy is None:
        policy = DriftPolicy()

    records = load_dataset(features_path)
    champion_model, metadata = load_champion()
    feature_names: list[str] = list(metadata.get("features", []))
    split = split_features(records, feature_names=feature_names or None)

    # Reference = same seasonal ISO weeks in prior years (prevents false monsoon vs full-year alarms)
    sorted_records = sorted(records, key=lambda r: (int(r["year"]), int(r["week"]), r["province"]))
    recent_records = sorted_records[-policy.recent_window_rows :]
    recent_weeks = {int(r["week"]) for r in recent_records}
    min_recent_ym = (int(recent_records[0]["year"]), int(recent_records[0]["week"]))

    seasonal_ref_records = [
        r
        for r in sorted_records
        if (int(r["year"]), int(r["week"])) < min_recent_ym and int(r["week"]) in recent_weeks
    ]
    use_seasonal_ref = len(seasonal_ref_records) >= 38
    monitored_features = [f for f in split.feature_names if f not in NON_DRIFT_CALENDAR_FEATURES]

    ref_x = (
        [[float(r[f]) for f in split.feature_names] for r in seasonal_ref_records]
        if use_seasonal_ref
        else split.train_x
    )
    recent_x = [[float(r[f]) for f in split.feature_names] for r in recent_records]

    ref_monitored_x = [
        [row[split.feature_names.index(f)] for f in monitored_features] for row in ref_x
    ]
    recent_monitored_x = [
        [row[split.feature_names.index(f)] for f in monitored_features] for row in recent_x
    ]

    detector = DriftDetector(psi_threshold=policy.psi_retrain_threshold)
    feature_drift = detector.compute_feature_drift(
        reference_data=ref_monitored_x,
        current_data=recent_monitored_x,
        feature_names=monitored_features,
    )

    psi_scores: dict[str, float] = feature_drift.get("psi_scores", {})
    max_psi = float(feature_drift.get("max_psi", 0.0))
    mean_psi = round(sum(psi_scores.values()) / max(1, len(psi_scores)), 4)
    drifted_features: list[str] = list(feature_drift.get("drifted_features", []))
    drifted_fraction = round(len(drifted_features) / max(1, len(monitored_features)), 4)
    moderate_warning_features = [
        name
        for name, score in psi_scores.items()
        if policy.psi_warning_threshold <= score < policy.psi_retrain_threshold
    ]

    ref_preds = champion_model.predict(ref_x)
    recent_preds = champion_model.predict(recent_x)
    pred_drift = detector.compute_prediction_drift(ref_preds, recent_preds)
    prediction_psi = float(pred_drift.get("prediction_psi", 0.0))

    online_perf = fetch_online_performance(api_url)
    concept_drift_triggered = bool(online_perf and online_perf.get("alert_triggered"))

    model_age_days = _parse_iso_age_days(metadata.get("promoted_at"))
    cadence_triggered = model_age_days is not None and model_age_days >= policy.max_model_age_days

    covariate_triggered = (
        max_psi >= policy.psi_retrain_threshold
        or drifted_fraction >= policy.drifted_feature_fraction_threshold
    )
    prediction_triggered = prediction_psi >= policy.prediction_psi_threshold

    trigger_reasons: list[str] = []
    if covariate_triggered:
        trigger_reasons.append(
            f"covariate_drift(max_psi={max_psi:.4f}, drifted_fraction={drifted_fraction:.2%})"
        )
    if prediction_triggered:
        trigger_reasons.append(f"prediction_drift(psi={prediction_psi:.4f})")
    if concept_drift_triggered and online_perf:
        trigger_reasons.append(f"concept_drift(rolling_mae={online_perf.get('rolling_mae')})")
    if cadence_triggered and model_age_days is not None:
        trigger_reasons.append(f"cadence_safety_net(age_days={model_age_days:.1f})")
    if force:
        trigger_reasons.append("manual_force")

    should_retrain = bool(trigger_reasons)
    status = (
        "RETRAIN_TRIGGERED"
        if should_retrain
        else ("WARNING_MODERATE_DRIFT" if moderate_warning_features else "HEALTHY")
    )

    return {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "status": status,
        "should_retrain": should_retrain,
        "trigger_reasons": trigger_reasons,
        "covariate_drift": {
            "reference_mode": "seasonal_matched_weeks" if use_seasonal_ref else "train_split",
            "max_psi": max_psi,
            "mean_psi": mean_psi,
            "drifted_features": drifted_features,
            "drifted_fraction": drifted_fraction,
            "moderate_warning_features": moderate_warning_features,
            "psi_scores": psi_scores,
        },
        "prediction_drift": {"prediction_psi": prediction_psi, "triggered": prediction_triggered},
        "concept_drift": {"online_perf": online_perf, "triggered": concept_drift_triggered},
        "cadence": {
            "model_age_days": round(model_age_days, 2) if model_age_days is not None else None,
            "max_age_days": policy.max_model_age_days,
            "triggered": cadence_triggered,
        },
        "incumbent": {
            "model_name": metadata.get("model_name"),
            "version": metadata.get("version"),
            "holdout_metrics": calculate_metrics(
                split.test_y, champion_model.predict(split.test_x)
            ),
        },
    }


def evaluate_champion_challenger(
    incumbent_metrics: dict[str, float],
    challenger_metrics: dict[str, float],
    max_mae_regression: float = 0.25,
) -> dict[str, Any]:
    """Validate Challenger against SLA thresholds and non-regression vs Incumbent Champion."""
    sla_result = validate_model_metrics(challenger_metrics)
    inc_mae = float(incumbent_metrics.get("mae", float("inf")))
    chal_mae = float(challenger_metrics.get("mae", float("inf")))
    mae_delta = round(chal_mae - inc_mae, 4)
    beats_or_matches_incumbent = chal_mae <= inc_mae + max_mae_regression

    approved = bool(sla_result["passed"]) and beats_or_matches_incumbent
    reasons = list(sla_result.get("failure_reasons", []))
    if not beats_or_matches_incumbent:
        reasons.append(
            f"Challenger MAE ({chal_mae:.3f}) regressed beyond tolerance (+{max_mae_regression:.3f}) "
            f"vs Incumbent MAE ({inc_mae:.3f})."
        )

    return {
        "approved": approved,
        "sla_gate": sla_result,
        "incumbent_mae": round(inc_mae, 4),
        "challenger_mae": round(chal_mae, 4),
        "mae_delta": mae_delta,
        "max_mae_regression": max_mae_regression,
        "reasons": reasons,
    }
