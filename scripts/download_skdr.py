from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
from pathlib import Path

from dengue_mlops.ingestion.skdr.discovery import build_pdf_url
from dengue_mlops.ingestion.skdr.downloader import download_pdf

RAW_DIR = Path("data/raw/skdr")
MANIFEST_PATH = Path("data/raw/skdr/manifest.csv")

FIELDNAMES = ["year", "week", "url", "status", "path", "error", "downloaded_at"]


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[tuple[int, int], dict]:
    if not manifest_path.exists():
        return {}

    with manifest_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return {(int(row["year"]), int(row["week"])): row for row in reader}


def save_manifest(
    records: dict[tuple[int, int], dict], manifest_path: Path = MANIFEST_PATH
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        for key in sorted(records):
            writer.writerow(records[key])


def download_reports(
    year: int, weeks: range, records: dict[tuple[int, int], dict], raw_dir: Path = RAW_DIR
) -> dict[str, int]:
    counts: dict[str, int] = {"success": 0, "already_exists": 0, "not_found": 0, "failed": 0}
    for week in weeks:
        url = build_pdf_url(year, week)
        output_path = raw_dir / str(year) / f"M{week:02d}_{year}.pdf"

        print(f"[{year}-W{week:02d}]")
        result = download_pdf(url=url, output_path=output_path, year=year, week=week)
        print(f"status: {result.status}")
        counts[result.status] = counts.get(result.status, 0) + 1

        records[(year, week)] = {
            "year": result.year,
            "week": result.week,
            "url": result.url,
            "status": result.status,
            "path": str(result.path) if result.path else "",
            "error": result.error or "",
            "downloaded_at": datetime.now(UTC).isoformat(),
        }
    return counts


def download_skdr_reports(
    years: list[int] | None = None,
    from_week: int = 1,
    to_week: int = 52,
    raw_dir: Path = RAW_DIR,
    manifest_path: Path = MANIFEST_PATH,
) -> dict[str, int]:
    """Download SKDR PDF bulletins for the requested years and week range."""
    if years is None:
        years = [2025, 2026]

    records = load_manifest(manifest_path=manifest_path)
    totals: dict[str, int] = {"success": 0, "already_exists": 0, "not_found": 0, "failed": 0}

    for year in years:
        summary = download_reports(
            year=year, weeks=range(from_week, to_week + 1), records=records, raw_dir=raw_dir
        )
        for k, v in summary.items():
            totals[k] = totals.get(k, 0) + v

    save_manifest(records, manifest_path=manifest_path)
    print(f"\nManifest saved to: {manifest_path}")
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="Download weekly Kemenkes SKDR PDF bulletins")
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=[2025, 2026],
        help="Years to check (default: 2025 2026)",
    )
    parser.add_argument("--from-week", type=int, default=1, help="First ISO week (default: 1)")
    parser.add_argument("--to-week", type=int, default=52, help="Last ISO week (default: 52)")
    args = parser.parse_args()

    download_skdr_reports(years=args.years, from_week=args.from_week, to_week=args.to_week)


if __name__ == "__main__":
    main()
