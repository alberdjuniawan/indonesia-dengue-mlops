from __future__ import annotations

import argparse
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from dengue_mlops.ingestion.weather.aggregation import aggregate_hourly_to_weekly
from dengue_mlops.ingestion.weather.client import ERA5LandClient
from dengue_mlops.ingestion.weather.parser import parse_timeseries
from dengue_mlops.ingestion.weather.spatial import (
    build_province_points,
    load_province_boundaries,
    normalize_province,
)

DENGUE_PATH = Path("data/processed/dengue.csv")
BOUNDARY_PATH = Path("data/raw/boundaries/indonesia_provinces.geojson")
RAW_DIR = Path("data/raw/weather/era5")
WEEKLY_OUTPUT = Path("data/processed/weather_weekly.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start", type=date.fromisoformat, default=None, help="Start date: YYYY-MM-DD"
    )
    parser.add_argument("--end", type=date.fromisoformat, default=None, help="End date: YYYY-MM-DD")
    parser.add_argument("--province", type=str, default=None, help="Optional province filter")
    parser.add_argument(
        "--skip-existing", action="store_true", help="Reuse existing raw ERA5 archive"
    )
    return parser.parse_args()


def get_skdr_date_range() -> tuple[date, date]:
    dengue = pd.read_csv(DENGUE_PATH)

    required = {"year", "week"}
    missing = required.difference(dengue.columns)

    if missing:
        raise ValueError("Missing dengue columns: " + ", ".join(sorted(missing)))

    periods = dengue[["year", "week"]].drop_duplicates().sort_values(["year", "week"])

    if periods.empty:
        raise ValueError("Dengue dataset contains no periods")

    first = periods.iloc[0]
    last = periods.iloc[-1]

    start = date.fromisocalendar(int(first["year"]), int(first["week"]), 1)
    end = date.fromisocalendar(int(last["year"]), int(last["week"]), 7)
    start = start - timedelta(days=28)

    return start, end


def resolve_date_range(args: argparse.Namespace) -> tuple[date, date]:
    default_start, default_end = get_skdr_date_range()

    start = args.start if args.start is not None else default_start
    end = args.end if args.end is not None else default_end

    if end < start:
        raise ValueError("--end must be >= --start")

    return start, end


def resolve_province_points(province_filter: str | None):
    boundaries = load_province_boundaries(BOUNDARY_PATH)
    points = build_province_points(boundaries)

    if province_filter is None:
        return points

    normalized = normalize_province(province_filter)
    filtered = [point for point in points if point.province == normalized]

    if not filtered:
        raise ValueError(f"Province not found: {province_filter}")

    return filtered


def raw_archive_path(province: str, start: date, end: date) -> Path:
    safe_name = province.upper().replace(" ", "_").replace("/", "_")
    return RAW_DIR / f"era5_land_timeseries_{safe_name}_{start.isoformat()}_{end.isoformat()}.zip"


def _has_cds_credentials() -> bool:
    return Path.home().joinpath(".cdsapirc").exists() or bool(os.getenv("CDSAPI_KEY"))


def _cached_province_archives(province: str) -> list[Path]:
    safe_name = province.upper().replace(" ", "_").replace("/", "_")
    if not RAW_DIR.exists():
        return []
    return sorted(RAW_DIR.glob(f"era5_land_timeseries_{safe_name}_*.zip"))


def _parse_archive_window(
    archive_path: Path, start: date, end: date, province: str
) -> pd.DataFrame:
    hourly = parse_timeseries(archive_path)
    expected_start = pd.Timestamp(start, tz="UTC")
    expected_end = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    hourly = hourly[
        (hourly["valid_time"] >= expected_start) & (hourly["valid_time"] <= expected_end)
    ].copy()
    if hourly.empty:
        return pd.DataFrame()
    return aggregate_hourly_to_weekly(hourly, province=province)


def process_province(*, client: ERA5LandClient | None, province_point, start: date, end: date, skip_existing: bool) -> pd.DataFrame:  # fmt: skip
    province = province_point.province.upper()
    archive_path = raw_archive_path(province, start, end)

    print()
    print(f"[{province}] {start.isoformat()} -> {end.isoformat()}")
    print(f"Representative point: {province_point.latitude:.4f}, {province_point.longitude:.4f}")

    if skip_existing and archive_path.exists():
        print("Using existing ERA5 archive...")
        weekly = _parse_archive_window(archive_path, start, end, province)
        if weekly.empty:
            raise ValueError(f"No weather data for {province}")
        print(f"Weekly rows: {len(weekly)}")
        return weekly

    cached_parts: list[pd.DataFrame] = []
    max_cached_end: date | None = None
    if skip_existing:
        for cached_zip in _cached_province_archives(province):
            print(f"Reusing cached archive: {cached_zip.name}")
            part = _parse_archive_window(cached_zip, start, end, province)
            if not part.empty:
                cached_parts.append(part)
                last_yr = int(part["year"].max())
                last_wk = int(part[part["year"] == last_yr]["week"].max())
                cached_end = date.fromisocalendar(last_yr, last_wk, 7)
                if max_cached_end is None or cached_end > max_cached_end:
                    max_cached_end = cached_end

        if max_cached_end is not None and max_cached_end >= end:
            weekly = combine_weekly(cached_parts)
            print(f"Weekly rows (from cached archives): {len(weekly)}")
            return weekly

    fetch_start = (
        max(start, max_cached_end + timedelta(days=1))
        if (skip_existing and max_cached_end is not None)
        else start
    )
    if skip_existing and not _has_cds_credentials():
        if cached_parts:
            weekly = combine_weekly(cached_parts)
            print(
                f"CDS credentials unavailable; returning {len(weekly)} cached rows up to {max_cached_end}."
            )
            return weekly
        raise RuntimeError(f"No cached ERA5 archive for {province} and CDS credentials missing.")

    if client is None:
        client = ERA5LandClient()
    tail_archive = raw_archive_path(province, fetch_start, end)
    print(f"Downloading ERA5-Land time-series ({fetch_start.isoformat()} -> {end.isoformat()})...")
    client.download_timeseries(
        start=fetch_start,
        end=end,
        latitude=province_point.latitude,
        longitude=province_point.longitude,
        output_path=tail_archive,
    )

    print("Parsing hourly data...")
    tail_weekly = _parse_archive_window(tail_archive, fetch_start, end, province)
    if not tail_weekly.empty:
        cached_parts.append(tail_weekly)

    if not cached_parts:
        raise ValueError(f"No weather data for {province}")

    weekly = combine_weekly(cached_parts)
    print(f"Weekly rows: {len(weekly)}")
    return weekly


def combine_weekly(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        raise ValueError("No weekly weather data generated")

    combined = pd.concat(frames, ignore_index=True)
    combined = (
        combined.drop_duplicates(subset=["province", "year", "week"], keep="last")
        .sort_values(["province", "year", "week"])
        .reset_index(drop=True)
    )

    return combined


def main() -> None:
    args = parse_args()

    if not DENGUE_PATH.exists():
        raise FileNotFoundError(DENGUE_PATH)
    if not BOUNDARY_PATH.exists():
        raise FileNotFoundError(BOUNDARY_PATH)

    start, end = resolve_date_range(args)
    province_points = resolve_province_points(args.province)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    WEEKLY_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    client: ERA5LandClient | None = None
    if not args.skip_existing:
        client = ERA5LandClient()
    weekly_parts: list[pd.DataFrame] = []

    if args.skip_existing and WEEKLY_OUTPUT.exists():
        existing_df = pd.read_csv(WEEKLY_OUTPUT)
        if not existing_df.empty:
            weekly_parts.append(existing_df)

    for point in province_points:
        try:
            weekly = process_province(
                client=client,
                province_point=point,
                start=start,
                end=end,
                skip_existing=args.skip_existing,
            )
        except Exception as exc:
            print(f"[{point.province}] failed: {type(exc).__name__}: {exc}")
            if not args.skip_existing or not WEEKLY_OUTPUT.exists():
                raise
            continue
        weekly_parts.append(weekly)

    weather_weekly = combine_weekly(weekly_parts)
    weather_weekly.to_csv(WEEKLY_OUTPUT, index=False)

    print()
    print("=" * 70)
    print("Weather ingestion completed")
    print(f"Output: {WEEKLY_OUTPUT}")
    print(f"Rows: {len(weather_weekly)}")
    print(f"Provinces: {weather_weekly['province'].nunique()}")
    print(f"Periods: {weather_weekly[['year', 'week']].drop_duplicates().shape[0]}")


if __name__ == "__main__":
    main()
