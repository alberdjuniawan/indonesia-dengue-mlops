from __future__ import annotations

import argparse
import contextlib
import csv
import io
from pathlib import Path

from dengue_mlops.ingestion.skdr.ocr import extract_dengue_ocr_table
from dengue_mlops.ingestion.skdr.page_locator import find_dengue_pages
from dengue_mlops.ingestion.skdr.validator import validate_dengue_rows

RAW_DIR = Path("data/raw/skdr")

OUTPUT_PATH = Path("data/processed/dengue.csv")

CUMULATIVE_PATH = Path("data/processed/dengue_cumulative.csv")

REPORT_PATH = Path("data/processed/dengue_ingestion_report.csv")


def _compact(value) -> str:
    if value is None:
        return ""

    if isinstance(value, (list, tuple, set)):
        return "; ".join(str(item) for item in value)

    return str(value)


def _extract_method(log: str) -> str:
    if "Extraction method: PDF text layer" in log:
        return "PDF_TEXT"

    if "Text layer incomplete; fallback to OCR" in log:
        return "OCR"

    return "UNKNOWN"


def _error_message(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _invalid_provinces(validation: dict) -> str:
    return _compact([item.get("province", "?") for item in validation.get("invalid_rows", [])])


def _discover_reports():
    reports = []

    if not RAW_DIR.exists():
        raise RuntimeError(f"RAW_DIR does not exist: {RAW_DIR}")

    for year_dir in sorted(RAW_DIR.iterdir()):
        if not year_dir.is_dir():
            continue

        try:
            year = int(year_dir.name)
        except ValueError:
            continue

        for pdf_path in sorted(year_dir.glob("*.pdf")):
            stem = pdf_path.stem.upper()

            if not stem.startswith("M"):
                continue

            try:
                week = int(stem.split("_")[0][1:])
            except (IndexError, ValueError):
                continue

            reports.append((pdf_path, year, week))

    return reports


def process_report(pdf_path: Path, year: int, week: int):
    dengue_pages = find_dengue_pages(pdf_path)

    if not dengue_pages:
        validation = {
            "status": "NO_PAGE",
            "row_count": 0,
            "missing_provinces": [],
            "duplicate_provinces": [],
            "invalid_rows": [],
        }

        return ([], validation, "UNKNOWN", "No dengue page found", None)

    page_number = int(dengue_pages[0])

    stdout_buffer = io.StringIO()

    try:
        with contextlib.redirect_stdout(stdout_buffer):
            rows = extract_dengue_ocr_table(pdf_path=pdf_path, page_number=page_number)

    except Exception as exc:
        log = stdout_buffer.getvalue()

        validation = {
            "status": "ERROR",
            "row_count": 0,
            "missing_provinces": [],
            "duplicate_provinces": [],
            "invalid_rows": [],
        }

        return ([], validation, _extract_method(log), _error_message(exc), page_number)

    log = stdout_buffer.getvalue()

    validation = validate_dengue_rows(rows)

    method = _extract_method(log)

    if validation["status"] != "VALID":
        return ([], validation, method, "Validation failed", page_number)

    result = []

    for row in rows:
        result.append(
            {"year": year, "week": week, "province": row["province"], "cases": row["cases"]}
        )

    return (result, validation, method, "", page_number)


def _load_existing_dengue(path: Path) -> dict[tuple[int, int, str], dict]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as file:
        return {
            (int(r["year"]), int(r["week"]), str(r["province"])): {
                "year": int(r["year"]),
                "week": int(r["week"]),
                "province": str(r["province"]),
                "cases": int(r["cases"]),
            }
            for r in csv.DictReader(file)
        }


def _load_existing_cumulative(path: Path) -> dict[tuple[int, int, str], dict]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as file:
        return {
            (int(r["year"]), int(r["week"]), str(r["province"])): {
                "year": int(r["year"]),
                "week": int(r["week"]),
                "province": str(r["province"]),
                "cases": int(r["cases"]),
            }
            for r in csv.DictReader(file)
        }


def _convert_cumulative_to_weekly(
    cumulative_rows: dict[tuple[int, int, str], dict],
) -> dict[tuple[int, int, str], dict]:
    """Convert YTD cumulative SKDR bulletin counts per (year, province) into weekly new cases."""
    by_year_prov: dict[tuple[int, str], list[tuple[int, int]]] = {}
    for (yr, wk, prov), row in cumulative_rows.items():
        by_year_prov.setdefault((yr, prov), []).append((wk, int(row["cases"])))

    weekly_rows: dict[tuple[int, int, str], dict] = {}
    for (yr, prov), points in by_year_prov.items():
        points.sort(key=lambda item: item[0])
        prev_wk: int | None = None
        prev_cum: int | None = None
        for wk, cum in points:
            if prev_wk is not None and prev_cum is not None and wk > prev_wk:
                weekly_val = max(0, round((cum - prev_cum) / (wk - prev_wk)))
            elif wk > 0:
                weekly_val = round(cum / wk)
            else:
                weekly_val = cum
            weekly_rows[(yr, wk, prov)] = {
                "year": yr,
                "week": wk,
                "province": prov,
                "cases": max(0, int(weekly_val)),
            }
            prev_wk = wk
            prev_cum = cum
    return weekly_rows


def _load_existing_report(path: Path) -> dict[tuple[int, int], dict]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as file:
        return {
            (int(r["year"]), int(r["week"])): dict(r)
            for r in csv.DictReader(file)
            if r.get("year") and r.get("week")
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse SKDR PDF reports into dengue.csv")
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Only parse SKDR periods not already present in dengue.csv and merge safely",
    )
    args = parser.parse_args()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    reports = _discover_reports()

    if not reports:
        raise RuntimeError("No SKDR PDF reports found.")

    existing_rows = _load_existing_dengue(OUTPUT_PATH) if args.incremental else {}
    existing_cumulative = _load_existing_cumulative(CUMULATIVE_PATH) if args.incremental else {}
    existing_report = _load_existing_report(REPORT_PATH) if args.incremental else {}
    existing_periods = {(yr, wk) for yr, wk, _ in existing_cumulative}
    if not args.incremental:
        existing_periods = set()
    elif existing_periods:
        reports = [(p, yr, wk) for p, yr, wk in reports if (yr, wk) not in existing_periods]
        if not reports:
            print("All discovered SKDR PDF reports are already present in dengue.csv.")
            return
    elif existing_rows:
        # First incremental run with pre-seeded weekly baseline (e.g. W01-W12): only fetch newer periods.
        max_existing_by_year: dict[int, int] = {}
        for yr, wk, _ in existing_rows:
            if yr not in max_existing_by_year or wk > max_existing_by_year[yr]:
                max_existing_by_year[yr] = wk
        reports = [(p, yr, wk) for p, yr, wk in reports if wk > max_existing_by_year.get(yr, 0)]
        if not reports:
            print("All discovered SKDR PDF reports are already covered in dengue.csv.")
            return

    cumulative_rows: dict[tuple[int, int, str], dict] = dict(existing_cumulative)
    report_map: dict[tuple[int, int], dict] = dict(existing_report)

    valid_count = 0
    failed_count = 0

    total = len(reports)

    for index, (pdf_path, year, week) in enumerate(reports, start=1):
        label = f"{year} M{week:02d}"

        (rows, validation, method, message, page_number) = process_report(pdf_path, year, week)

        status = validation.get("status", "ERROR")

        is_valid = status == "VALID"

        missing = _compact(validation.get("missing_provinces", []))

        invalid = _invalid_provinces(validation)

        duplicate = _compact(validation.get("duplicate_provinces", []))

        if is_valid:
            valid_count += 1

            for row in rows:
                cumulative_rows[(int(row["year"]), int(row["week"]), str(row["province"]))] = row

            print(f"[{index:>2}/{total}] {label:<10} OK   {len(rows):>2} rows  {method}")

        else:
            failed_count += 1

            if missing:
                detail = f"missing={missing}"

            elif invalid:
                detail = f"invalid={invalid}"

            elif duplicate:
                detail = f"duplicate={duplicate}"

            else:
                detail = message or "unknown error"

            print(
                f"[{index:>2}/{total}] "
                f"{label:<10} "
                f"FAIL "
                f"{status:<8} "
                f"rows="
                f"{validation.get('row_count', 0):>2} "
                f"{detail}"
            )

        report_map[(int(year), int(week))] = {
            "year": year,
            "week": week,
            "report": pdf_path.name,
            "page": (page_number if page_number is not None else ""),
            "extraction_method": method,
            "status": status,
            "row_count": validation.get("row_count", 0),
            "missing_provinces": missing,
            "duplicate_provinces": duplicate,
            "invalid_provinces": invalid,
            "message": message,
        }

    weekly_from_cumulative = _convert_cumulative_to_weekly(cumulative_rows)
    merged_rows = dict(existing_rows)
    merged_rows.update(weekly_from_cumulative)
    all_rows = list(merged_rows.values())

    if not all_rows:
        raise RuntimeError("No valid dengue data extracted.")

    all_rows.sort(key=lambda row: (int(row["year"]), int(row["week"]), str(row["province"])))
    cumulative_out = sorted(
        cumulative_rows.values(),
        key=lambda row: (int(row["year"]), int(row["week"]), str(row["province"])),
    )
    report_rows = [report_map[k] for k in sorted(report_map)]

    with CUMULATIVE_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["year", "week", "province", "cases"])
        writer.writeheader()
        writer.writerows(cumulative_out)

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["year", "week", "province", "cases"])

        writer.writeheader()

        writer.writerows(all_rows)

    with REPORT_PATH.open("w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "year",
            "week",
            "report",
            "page",
            "extraction_method",
            "status",
            "row_count",
            "missing_provinces",
            "duplicate_provinces",
            "invalid_provinces",
            "message",
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()

        writer.writerows(report_rows)

    print()

    print("=" * 70)

    print("DATASET BUILD SUMMARY")

    print("=" * 70)

    print(f"Reports processed : {total}")

    print(f"Valid reports     : {valid_count}")

    print(f"Failed reports    : {failed_count}")

    print(f"Valid rows        : {len(all_rows)}")

    print(f"Dataset           : {OUTPUT_PATH}")

    print(f"Ingestion report  : {REPORT_PATH}")

    pdf_text_count = sum(
        1
        for item in report_rows
        if item["status"] == "VALID" and item["extraction_method"] == "PDF_TEXT"
    )

    ocr_count = sum(
        1
        for item in report_rows
        if item["status"] == "VALID" and item["extraction_method"] == "OCR"
    )

    print()

    print("EXTRACTION METHODS")

    print(f"PDF text layer   : {pdf_text_count}")

    print(f"OCR fallback     : {ocr_count}")

    if failed_count:
        print()

        print("FAILED REPORTS")

        for item in report_rows:
            if item["status"] == "VALID":
                continue

            detail = (
                item["missing_provinces"]
                or item["invalid_provinces"]
                or item["duplicate_provinces"]
                or item["message"]
                or "see ingestion report"
            )

            print(f"- {item['year']} M{int(item['week']):02d}: {item['status']} | {detail}")

    print("=" * 70)


if __name__ == "__main__":
    main()
