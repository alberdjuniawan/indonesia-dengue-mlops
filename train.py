"""ML Training & MLflow Experiment Management Entrypoint.

Indonesian Dengue Forecasting MLOps Pipeline:
- Leakage-free temporal time-series split (Train: <=2024, Val: 2025 W01-W26, Test: 2025 W27-2026 W13).
- MLflow tracking for hyperparameters, split metrics (RMSE, MAE, R², WAPE), and PyFunc artifacts.
- Multi-run experiment sweep (Baseline Lag-1, Ridge alpha sweeps, Gradient Ensemble, PyTorch MLP).
- Deterministic champion selection via minimum Validation MAE and Model Registry promotion (`@champion`).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root, src/, and scripts/ are on Python path
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

for p in (PROJECT_ROOT, SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.train import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_FEATURES_PATH,
    DEFAULT_TRACKING_URI,
    DengueMLflowWrapper,
    configure_mlflow,
    export_champion_metadata,
    main,
    parse_args,
    register_champion_to_mlflow,
    run_experiment_suite,
    train_single_run,
)

__all__ = [
    "DEFAULT_EXPERIMENT_NAME",
    "DEFAULT_FEATURES_PATH",
    "DEFAULT_TRACKING_URI",
    "DengueMLflowWrapper",
    "configure_mlflow",
    "export_champion_metadata",
    "main",
    "parse_args",
    "register_champion_to_mlflow",
    "run_experiment_suite",
    "train_single_run",
]

if __name__ == "__main__":
    main()
