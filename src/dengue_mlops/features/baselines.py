from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from .pipeline import OUTPUT_CSV_PATH, POPULATION_PATH

DEFAULT_BASELINES_PATH = Path("config/province_baselines.json")


def export_province_baselines(
    features_path: Path = OUTPUT_CSV_PATH,
    population_path: Path = POPULATION_PATH,
    output_path: Path = DEFAULT_BASELINES_PATH,
) -> Path:
    """Export the latest per-province 21-feature baseline payloads for serving UI and batch runs."""
    pop_map: dict[str, int] = {}
    with population_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pop_map[row["province"]] = int(float(row["population"]))

    latest: dict[str, tuple[tuple[int, int], dict[str, str]]] = {}
    with features_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            prov = row["province"]
            key = (int(row["year"]), int(row["week"]))
            if prov not in latest or key > latest[prov][0]:
                latest[prov] = (key, row)

    baselines: list[dict[str, Any]] = []
    for prov in sorted(pop_map):
        if prov not in latest:
            continue
        (yr, wk), r = latest[prov]
        pop = pop_map[prov]
        next_wk = wk + 1 if wk < 52 else 1
        next_yr = yr if wk < 52 else yr + 1
        angle = 2.0 * math.pi * next_wk / 52.0

        c1 = float(r["cases_current"])
        c2 = float(r["cases_lag_1"])
        c3 = float(r["cases_lag_2"])
        c4 = float(r["cases_lag_3"])
        mean4 = (c1 + c2 + c3 + c4) / 4.0
        std4 = math.sqrt(sum((v - mean4) ** 2 for v in (c1, c2, c3, c4)) / 4.0)

        baselines.append(
            {
                "province": prov,
                "year": next_yr,
                "week": next_wk,
                "cases_lag_1": round(c1, 2),
                "cases_lag_2": round(c2, 2),
                "cases_lag_3": round(c3, 2),
                "cases_lag_4": round(c4, 2),
                "cases_roll_mean_4w": round(mean4, 2),
                "cases_roll_std_4w": round(std4, 2),
                "incidence_lag_1": round((c1 / pop) * 100000.0, 4),
                "incidence_lag_2": round((c2 / pop) * 100000.0, 4),
                "temp_mean_lag_1": round(float(r["temp_mean_lag_1"]), 2),
                "temp_mean_lag_2": round(float(r["temp_mean_lag_2"]), 2),
                "temp_roll_mean_4w": round(float(r["temp_roll_mean_4w"]), 2),
                "humidity_mean_lag_1": round(float(r["humidity_mean_lag_1"]), 2),
                "humidity_mean_lag_2": round(float(r["humidity_mean_lag_2"]), 2),
                "humidity_roll_mean_4w": round(float(r["humidity_roll_mean_4w"]), 2),
                "rainfall_sum_lag_1": round(float(r["rainfall_sum_lag_1"]), 2),
                "rainfall_sum_lag_2": round(float(r["rainfall_sum_lag_2"]), 2),
                "rainfall_roll_sum_4w": round(float(r["rainfall_roll_sum_4w"]), 2),
                "wind_speed_lag_1": round(float(r["wind_speed_lag_1"]), 2),
                "sin_week": round(math.sin(angle), 4),
                "cos_week": round(math.cos(angle), 4),
                "population": pop,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(baselines, indent=2), encoding="utf-8")
    return output_path
