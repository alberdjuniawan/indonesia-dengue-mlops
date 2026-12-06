"""Closed-loop scheduled ingestion, drift detection, and continual learning pipeline."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dengue_mlops.features.baselines import export_province_baselines
from dengue_mlops.features.pipeline import build_and_save_features
from dengue_mlops.ingestion.population.client import BPSClient
from dengue_mlops.ingestion.population.service import ingest_population
from dengue_mlops.modeling.dataset import load_dataset, split_features
from dengue_mlops.modeling.metrics import calculate_metrics
from dengue_mlops.modeling.registry import REGISTRY_DIR, load_champion, promote_to_staging
from dengue_mlops.monitoring.continual import (
    CONTINUAL_REPORT_PATH,
    DriftPolicy,
    evaluate_champion_challenger,
    evaluate_drift_and_triggers,
)
from scripts.download_skdr import download_skdr_reports
from scripts.download_skdr import load_manifest as load_skdr_manifest
from scripts.export_serving_model import export_serving_model
from scripts.generate_weather_data import main as generate_weather_dataset
from scripts.ingest_data import run_ingestion
from scripts.train import DEFAULT_TRACKING_URI, run_experiment_suite

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("continual_pipeline")


def _has_cds_credentials() -> bool:
    return Path.home().joinpath(".cdsapirc").exists() or bool(os.getenv("CDSAPI_KEY"))


def _has_bps_api_key() -> bool:
    key = os.getenv("BPS_API_KEY", "").strip()
    return bool(key) and key != "your_bps_api_key_here"


def _has_ocr_stack() -> bool:
    return any(
        importlib.util.find_spec(pkg) is not None
        for pkg in ("pymupdf", "paddleocr", "easyocr", "pytesseract")
    )


def _csv_max_period(path: Path) -> tuple[int, int] | None:
    if not path.exists():
        return None
    latest: tuple[int, int] | None = None
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            yr = row.get("year")
            wk = row.get("week")
            if not yr or not wk:
                continue
            key = (int(yr), int(wk))
            if latest is None or key > latest:
                latest = key
    return latest


def _has_pending_skdr_pdfs(
    raw_dir: Path = Path("data/raw/skdr"),
    dengue_csv: Path = Path("data/processed/dengue.csv"),
    report_csv: Path = Path("data/processed/dengue_ingestion_report.csv"),
) -> bool:
    if not raw_dir.exists():
        return False
    ingested_periods: set[tuple[int, int]] = set()
    if dengue_csv.exists():
        with dengue_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("year") and row.get("week"):
                    ingested_periods.add((int(row["year"]), int(row["week"])))
    resolved_periods: set[tuple[int, int]] = set()
    if report_csv.exists():
        with report_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("year") and row.get("week"):
                    status = str(row.get("status", "")).upper()
                    if status in {"VALID", "NO_PAGE", "PARTIAL"}:
                        resolved_periods.add((int(row["year"]), int(row["week"])))
    for year_dir in raw_dir.iterdir():
        if not year_dir.is_dir():
            continue
        try:
            yr = int(year_dir.name)
        except ValueError:
            continue
        for pdf in year_dir.glob("M*.pdf"):
            try:
                wk = int(pdf.stem.upper().split("_")[0][1:])
            except (IndexError, ValueError):
                continue
            if (yr, wk) not in ingested_periods and (yr, wk) not in resolved_periods:
                return True
    return False


def run_automated_ingestion(
    source_mode: str = "auto", fallback_mode: str = "periodic", refresh_population: bool = False
) -> dict[str, Any]:
    """Run real SKDR PDF + BPS + ERA5-Land ingestion with configurable fallback.

    source_mode:
      - 'real': strictly use live SKDR/OCR + BPS + ERA5-Land (fails if prerequisites missing)
      - 'auto': attempt real SKDR PDF download/OCR + BPS + ERA5-Land; fall back gracefully
      - 'synthetic': skip external endpoints and run periodic synthetic/fallback generator
      - 'none': skip ingestion completely
    """
    load_dotenv()
    report: dict[str, Any] = {
        "source_mode": source_mode,
        "skdr": "skipped",
        "population": "skipped",
        "weather": "skipped",
    }

    if source_mode == "none":
        return report

    if source_mode == "synthetic":
        run_ingestion(mode=fallback_mode)
        generate_weather_dataset()
        report["skdr"] = f"synthetic_{fallback_mode}"
        report["weather"] = "synthetic_aligned"
        return report

    # 1. SKDR PDF Download + PDF/OCR Dataset Build
    now_iso = datetime.now(UTC).isocalendar()
    current_year = int(now_iso.year)
    current_week = min(52, int(now_iso.week))

    dengue_csv = Path("data/processed/dengue.csv")
    dengue_max = _csv_max_period(dengue_csv)
    manifest = load_skdr_manifest()
    raw_year_dir = Path("data/raw/skdr") / str(current_year)
    existing_pdfs = {
        int(p.stem.upper().split("_")[0][1:])
        for p in (raw_year_dir.glob("M*.pdf") if raw_year_dir.exists() else [])
    }
    if dengue_max and dengue_max[0] == current_year:
        base_week = dengue_max[1] + 1
    else:
        base_week = 1
    weeks_to_fetch = [
        wk
        for wk in range(max(1, base_week), current_week + 1)
        if wk not in existing_pdfs
        and (
            manifest.get((current_year, wk), {}).get("status") != "not_found"
            or wk >= max(1, current_week - 2)
        )
    ]

    newly_downloaded = 0
    if weeks_to_fetch:
        try:
            dl_summary = download_skdr_reports(
                years=[current_year], from_week=min(weeks_to_fetch), to_week=max(weeks_to_fetch)
            )
            report["skdr_download"] = dl_summary
            newly_downloaded = dl_summary.get("success", 0)
        except Exception as exc:
            if source_mode == "real":
                raise
            logger.warning(f"SKDR download check failed ({exc}); using existing dataset.")
            report["skdr_download"] = {"error": str(exc)}
            newly_downloaded = 0
    else:
        report["skdr_download"] = {"status": "up_to_date", "latest_week": current_week}

    has_pending_pdfs = _has_pending_skdr_pdfs(dengue_csv=dengue_csv)
    if (newly_downloaded > 0 or has_pending_pdfs or not dengue_csv.exists()) and _has_ocr_stack():
        logger.info("Building dengue.csv from downloaded SKDR PDFs (text layer + OCR)...")
        cmd = [sys.executable, "scripts/build_dengue_dataset.py"]
        if dengue_csv.exists():
            cmd.append("--incremental")
        subprocess.run(cmd, check=True)
        report["skdr"] = "real_skdr_pdf_parsed"
    elif (newly_downloaded > 0 or has_pending_pdfs) and not _has_ocr_stack():
        msg = "SKDR PDFs pending parsing, but optional 'ocr' extra (paddleocr) is not installed."
        if source_mode == "real":
            raise RuntimeError(msg)
        logger.warning(f"{msg} Keeping existing {dengue_csv}.")
        report["skdr"] = "downloaded_pdf_pending_ocr_extra"
    elif not dengue_csv.exists():
        if source_mode == "real":
            raise RuntimeError("data/processed/dengue.csv missing and OCR extra unavailable.")
        run_ingestion(mode=fallback_mode)
        report["skdr"] = f"fallback_{fallback_mode}"
    else:
        report["skdr"] = "existing_up_to_date"

    # 2. BPS Population Ingestion
    pop_csv = Path("data/processed/population.csv")
    if _has_bps_api_key() and (refresh_population or not pop_csv.exists()):
        try:
            with BPSClient() as client:
                pop_report = ingest_population(client=client, force=refresh_population)
            report["population"] = f"bps_api_{pop_report.get('status', 'ok')}"
        except Exception as exc:
            if source_mode == "real":
                raise
            logger.warning(f"BPS API ingestion failed ({exc}); keeping snapshot.")
            report["population"] = f"snapshot_fallback ({exc})"
    else:
        report["population"] = "snapshot_up_to_date" if pop_csv.exists() else "missing"

    # 3. ERA5-Land Weather Ingestion & Alignment
    boundary_path = Path("data/raw/boundaries/indonesia_provinces.geojson")
    weather_csv = Path("data/processed/weather_weekly.csv")
    if not boundary_path.exists():
        try:
            subprocess.run([sys.executable, "scripts/download_boundaries.py"], check=True)
        except Exception as exc:
            if source_mode == "real":
                raise
            logger.warning(f"Boundary download failed ({exc}).")

    era5_dir = Path("data/raw/weather/era5")
    has_cached_era5 = era5_dir.exists() and any(era5_dir.glob("*.zip"))
    dengue_max = _csv_max_period(dengue_csv)
    weather_max = _csv_max_period(weather_csv)
    weather_needs_update = not weather_csv.exists() or (
        dengue_max is not None and (weather_max is None or dengue_max > weather_max)
    )
    if (_has_cds_credentials() and weather_needs_update) or (
        has_cached_era5 and weather_needs_update
    ):
        try:
            subprocess.run(
                [sys.executable, "scripts/fetch_weather.py", "--skip-existing"], check=True
            )
            report["weather"] = "era5_land_processed"
        except Exception as exc:
            if source_mode == "real":
                raise
            logger.warning(
                f"ERA5-Land weather fetch/parse failed ({exc}); keeping/aligning weather."
            )
            if not weather_csv.exists():
                generate_weather_dataset()
                report["weather"] = "fallback_generated"
            else:
                report["weather"] = f"existing_preserved ({exc})"
    elif not weather_csv.exists():
        if source_mode == "real":
            raise RuntimeError("CDS credentials missing and weather_weekly.csv does not exist.")
        generate_weather_dataset()
        report["weather"] = "fallback_generated"
    else:
        report["weather"] = "existing_up_to_date"

    return report


def _snapshot_registry_files(registry_dir: Path = REGISTRY_DIR) -> dict[Path, str]:
    files = [
        registry_dir / "champion_model.json",
        registry_dir / "model_metadata.json",
        registry_dir / "champion_metadata.json",
    ]
    return {p: p.read_text(encoding="utf-8") for p in files if p.exists()}


def _restore_registry_files(snapshot: dict[Path, str]) -> None:
    for path, content in snapshot.items():
        path.write_text(content, encoding="utf-8")


def _notify_api_reload(api_url: str | None) -> bool:
    if not api_url:
        return False
    try:
        resp = httpx.post(f"{api_url.rstrip('/')}/v1/model/reload", timeout=5.0)
        resp.raise_for_status()
        logger.info(f"Hot-reloaded serving API at {api_url}: {resp.json()}")
        return True
    except httpx.HTTPError as exc:
        logger.warning(f"Could not notify API reload at {api_url}: {exc}")
        return False


def run_continual_pipeline(
    ingestion_source: str = "auto",
    ingest_mode: str = "periodic",
    refresh_population: bool = False,
    check_only: bool = False,
    force: bool = False,
    psi_threshold: float = 0.25,
    max_age_days: int = 30,
    api_url: str | None = None,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    export_serving: bool = True,
    report_path: Path = CONTINUAL_REPORT_PATH,
) -> dict[str, Any]:
    features_path = Path("data/features/features.csv")
    ingestion_report: dict[str, Any] = {"source_mode": "skipped"}

    # Stage 1: Automated Ingestion (SKDR + BPS + ERA5-Land) & Feature Refresh
    if ingestion_source != "none" and not check_only:
        logger.info(f"[Stage 1/4] Running automated data ingestion (source={ingestion_source})...")
        ingestion_report = run_automated_ingestion(
            source_mode=ingestion_source,
            fallback_mode=ingest_mode,
            refresh_population=refresh_population,
        )
        logger.info("Rebuilding temporal feature matrix...")
        features_path = build_and_save_features()
        baselines_path = export_province_baselines(features_path=features_path)
        logger.info(f"Updated province baselines: {baselines_path}")

    # Stage 2: Multi-Signal Drift & Health Evaluation
    logger.info("[Stage 2/4] Evaluating covariate, prediction, concept drift & cadence...")
    policy = DriftPolicy(
        psi_retrain_threshold=psi_threshold,
        prediction_psi_threshold=psi_threshold,
        max_model_age_days=max_age_days,
    )
    drift_summary = evaluate_drift_and_triggers(
        features_path=features_path, policy=policy, api_url=api_url, force=force
    )
    logger.info(
        f"Drift status={drift_summary['status']} | max_psi={drift_summary['covariate_drift']['max_psi']} "
        f"| pred_psi={drift_summary['prediction_drift']['prediction_psi']} "
        f"| reasons={drift_summary['trigger_reasons']}"
    )

    result: dict[str, Any] = {
        "run_at": datetime.now(UTC).isoformat(),
        "ingestion": ingestion_report,
        "check_only": check_only,
        "drift_assessment": drift_summary,
        "action": "CHECK_ONLY" if check_only else "SKIPPED_NO_DRIFT",
    }

    if check_only or not drift_summary["should_retrain"]:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    # Stage 3: Retrain Challenger with Snapshot for Safe Rollback
    logger.info("[Stage 3/4] Drift/cadence trigger active -> retraining MLflow challenger...")
    snapshot = _snapshot_registry_files()
    incumbent_metrics = drift_summary["incumbent"]["holdout_metrics"]

    train_res = run_experiment_suite(
        features_path=features_path, tracking_uri=tracking_uri, device="cpu"
    )
    challenger_model, challenger_meta = load_champion()
    records = load_dataset(features_path)
    split = split_features(records, feature_names=challenger_meta["features"])
    challenger_metrics = calculate_metrics(split.test_y, challenger_model.predict(split.test_x))

    # Stage 4: Champion-Challenger Gate + SLA Gate
    logger.info("[Stage 4/4] Evaluating Challenger vs Incumbent & SLA thresholds...")
    gate = evaluate_champion_challenger(
        incumbent_metrics=incumbent_metrics, challenger_metrics=challenger_metrics
    )
    result["champion_challenger_gate"] = gate

    if gate["approved"]:
        promotion = promote_to_staging(
            model_name="DengueOutbreakForecaster",
            version=str(train_res["model_version"]),
            tracking_uri=tracking_uri,
            metrics=challenger_metrics,
            reason=f"Continual learning promoted ({', '.join(drift_summary['trigger_reasons'])})",
            actor="Scheduled Continual Pipeline",
        )
        result["registry_promotion"] = promotion
        if export_serving:
            export_serving_model(output_dir=Path("models/mlflow_serving_model"))
        export_province_baselines(features_path=features_path)
        result["api_reloaded"] = _notify_api_reload(api_url)
        result["action"] = "PROMOTED"
        logger.info(
            f"Challenger v{train_res['model_version']} APPROVED & promoted "
            f"(MAE {gate['incumbent_mae']} -> {gate['challenger_mae']})."
        )
    else:
        _restore_registry_files(snapshot)
        result["action"] = "ROLLED_BACK"
        logger.warning(
            f"Challenger REJECTED -> rolled back to Incumbent. Reasons: {gate['reasons']}"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scheduled ingestion, drift detection & continual learning orchestrator"
    )
    parser.add_argument(
        "--ingestion-source",
        choices=["auto", "real", "synthetic", "none"],
        default="auto",
        help="Data source strategy: real (SKDR+BPS+ERA5), auto (real with graceful fallback), synthetic, none",
    )
    parser.add_argument(
        "--ingest-mode",
        choices=["periodic", "continual"],
        default="periodic",
        help="Fallback ingestion mode if synthetic fallback is used (default: periodic)",
    )
    parser.add_argument(
        "--refresh-population",
        action="store_true",
        help="Force refresh of BPS census population when BPS_API_KEY is available",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only evaluate drift/triggers without ingesting or retraining",
    )
    parser.add_argument("--force", action="store_true", help="Force challenger retraining")
    parser.add_argument("--psi-threshold", type=float, default=0.25)
    parser.add_argument("--max-age-days", type=int, default=30)
    parser.add_argument(
        "--api-url",
        type=str,
        default=None,
        help="Optional live FastAPI URL (e.g., http://localhost:8000) for concept drift & hot reload",
    )
    parser.add_argument("--tracking-uri", type=str, default=DEFAULT_TRACKING_URI)
    parser.add_argument(
        "--no-export-serving",
        action="store_true",
        help="Skip exporting models/mlflow_serving_model after promotion",
    )
    args = parser.parse_args()

    res = run_continual_pipeline(
        ingestion_source=args.ingestion_source,
        ingest_mode=args.ingest_mode,
        refresh_population=args.refresh_population,
        check_only=args.check_only,
        force=args.force,
        psi_threshold=args.psi_threshold,
        max_age_days=args.max_age_days,
        api_url=args.api_url,
        tracking_uri=args.tracking_uri,
        export_serving=not args.no_export_serving,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
