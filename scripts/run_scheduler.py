"""Lightweight interval scheduler for automated ingestion, drift detection, and continual learning."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.continual_pipeline import run_continual_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("scheduler")

_running = True


def _handle_stop(signum: int, _frame: object) -> None:
    global _running
    logger.info(f"Received signal {signum}; shutting down scheduler cleanly...")
    _running = False


def main() -> None:
    parser = argparse.ArgumentParser(description="Periodic continual-learning scheduler")
    parser.add_argument(
        "--interval-hours",
        type=float,
        default=float(os.getenv("CONTINUAL_INTERVAL_HOURS", "168")),
        help="Hours between scheduled runs (default: 168 = weekly)",
    )
    parser.add_argument(
        "--ingestion-source", choices=["auto", "real", "synthetic", "none"], default="auto"
    )
    parser.add_argument(
        "--api-url", type=str, default=os.getenv("DENGUE_API_URL", "http://localhost:8000")
    )
    parser.add_argument(
        "--psi-threshold", type=float, default=float(os.getenv("DRIFT_PSI_THRESHOLD", "0.25"))
    )
    parser.add_argument(
        "--run-on-start",
        action="store_true",
        help="Execute one cycle immediately on startup before sleeping",
    )
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    interval_seconds = max(60.0, args.interval_hours * 3600.0)
    logger.info(
        f"Continual learning scheduler started (interval={args.interval_hours}h, "
        f"source={args.ingestion_source}, psi_threshold={args.psi_threshold}, api_url={args.api_url})"
    )

    first_cycle = True
    while _running:
        if not first_cycle or args.run_on_start:
            try:
                res = run_continual_pipeline(
                    ingestion_source=args.ingestion_source,
                    psi_threshold=args.psi_threshold,
                    api_url=args.api_url,
                    export_serving=False,
                )
                logger.info(f"Scheduled cycle finished: action={res['action']}")
            except Exception:
                logger.exception("Scheduled cycle failed")
        first_cycle = False

        slept = 0.0
        while _running and slept < interval_seconds:
            chunk = min(5.0, interval_seconds - slept)
            time.sleep(chunk)
            slept += chunk


if __name__ == "__main__":
    main()
