"""LK-11: Traffic & Data Drift Workload Simulator for 3-Replica MLflow Serving.

Sends a two-phase workload to the load-balanced MLflow serving endpoint
(`http://localhost:8080/invocations`):
1. Baseline phase: realistic surveillance feature payloads sampled with minor
   jitter so each replica builds a clean reference window (PSI < 0.10).
2. Drift phase: shifted climate covariates and surging lag cases simulating
   seasonal outbreak / El Nino distribution shift (PSI >= 0.20).

Run:
    uv run python scripts/simulate_traffic.py --baseline 90 --drift 90 --delay 0.25
"""

from __future__ import annotations

import argparse
import random
import time
from typing import Any

import httpx

BASELINE_VECTOR = [
    57.0,
    60.0,
    60.0,
    70.0,
    63.0,
    7.04,
    1.0345,
    1.0889,
    26.29,
    26.34,
    26.3,
    85.9,
    86.3,
    86.47,
    86.6,
    85.5,
    351.3,
    2.68,
    0.5681,
    0.823,
    5510000.0,
]


def make_baseline_sample(rng: random.Random) -> list[float]:
    vec = list(BASELINE_VECTOR)
    scale = rng.uniform(0.85, 1.15)
    for idx in (0, 1, 2, 3, 4):
        vec[idx] = round(max(1.0, vec[idx] * scale), 2)
    vec[8] = round(vec[8] + rng.uniform(-0.5, 0.5), 2)
    vec[11] = round(min(99.0, vec[11] + rng.uniform(-2.0, 2.0)), 2)
    vec[14] = round(max(0.0, vec[14] + rng.uniform(-10.0, 10.0)), 2)
    return vec


def make_drifted_sample(rng: random.Random) -> list[float]:
    vec = list(BASELINE_VECTOR)
    surge = rng.uniform(5.5, 9.5)
    for idx in (0, 1, 2, 3, 4):
        vec[idx] = round(vec[idx] * surge, 2)
    vec[5] = round(vec[5] * 4.5, 2)
    vec[6] = round(vec[6] * surge, 4)
    vec[7] = round(vec[7] * surge, 4)
    vec[8] = round(vec[8] + rng.uniform(3.5, 5.2), 2)  # +4C temperature shift
    vec[9] = round(vec[9] + rng.uniform(3.2, 4.8), 2)
    vec[10] = round(vec[10] + rng.uniform(3.0, 4.5), 2)
    vec[11] = round(min(99.5, vec[11] + rng.uniform(8.0, 11.0)), 2)  # Extreme humidity
    vec[14] = round(vec[14] * rng.uniform(2.5, 3.8), 2)  # Heavy rainfall spike
    vec[16] = round(vec[16] * rng.uniform(2.4, 3.5), 2)
    return vec


def send_batch(
    client: httpx.Client, url: str, count: int, delay: float, generator: Any, label: str
) -> tuple[int, list[float]]:
    preds: list[float] = []
    ok = 0
    for i in range(1, count + 1):
        payload = {"inputs": [generator()]}
        resp = client.post(url, json=payload, timeout=10.0)
        if resp.status_code == 200:
            ok += 1
            data = resp.json()
            if isinstance(data.get("predictions"), list) and data["predictions"]:
                preds.append(float(data["predictions"][0]))
        if i % 15 == 0 or i == count:
            last_p = preds[-1] if preds else 0.0
            print(f"[{label}] {i}/{count} ok={ok} last_pred={last_p:.2f}")
        time.sleep(delay)
    return ok, preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate MLflow serving load and data drift")
    parser.add_argument("--url", default="http://localhost:8080/invocations")
    parser.add_argument("--baseline", type=int, default=90)
    parser.add_argument("--drift", type=int, default=90)
    parser.add_argument("--delay", type=float, default=0.22)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    with httpx.Client() as client:
        print(f"Phase 1: Sending {args.baseline} baseline requests to {args.url}...")
        ok_b, preds_b = send_batch(
            client, args.url, args.baseline, args.delay, lambda: make_baseline_sample(rng), "BASE"
        )
        print(
            f"Phase 1 complete: {ok_b}/{args.baseline} succeeded "
            f"(avg_pred={sum(preds_b) / max(1, len(preds_b)):.2f})"
        )

        print(f"\nPhase 2: Sending {args.drift} drifted requests to {args.url}...")
        ok_d, preds_d = send_batch(
            client, args.url, args.drift, args.delay, lambda: make_drifted_sample(rng), "DRIFT"
        )
        print(
            f"Phase 2 complete: {ok_d}/{args.drift} succeeded "
            f"(avg_pred={sum(preds_d) / max(1, len(preds_d)):.2f})"
        )


if __name__ == "__main__":
    main()
