from pathlib import Path
from unittest.mock import patch

import numpy as np

from dengue_mlops.ingestion.skdr import ocr


def test_extract_dengue_ocr_table_uses_text_layer_before_layout_detection(monkeypatch) -> None:
    pdf_path = Path("tests/fixtures/skdr/sample_skdr.pdf")
    assert pdf_path.exists()

    layout_called = False

    def fail_if_called(_image):
        nonlocal layout_called
        layout_called = True
        raise AssertionError("detect_layout must not be called when text layer succeeds")

    monkeypatch.setattr(ocr, "detect_layout", fail_if_called)
    monkeypatch.setattr(
        ocr,
        "parse_dengue_page",
        lambda *_args, **_kwargs: [{"province": f"P{i}", "cases": i} for i in range(38)],
    )

    rows = ocr.extract_dengue_ocr_table(pdf_path, page_number=1)
    assert len(rows) == 38
    assert layout_called is False


def test_detect_layout_falls_back_when_probe_fails(monkeypatch) -> None:
    ocr.get_layout_model.cache_clear()
    ocr._probe_import_in_subprocess.cache_clear()
    monkeypatch.setattr(ocr, "_probe_import_in_subprocess", lambda _snippet: False)

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    layout_df = ocr.detect_layout(img)
    assert not layout_df.empty
    assert layout_df.iloc[0]["label"] == "chart"
    assert float(layout_df.iloc[0]["x2"]) < 1920


def test_get_ocr_reader_falls_back_when_probe_fails(monkeypatch) -> None:
    ocr.get_ocr_reader.cache_clear()
    ocr._probe_import_in_subprocess.cache_clear()
    monkeypatch.setattr(ocr, "_probe_import_in_subprocess", lambda _snippet: False)

    with patch("dengue_mlops.ingestion.skdr.ocr.shutil.which", return_value="/usr/bin/tesseract"):
        reader = ocr.get_ocr_reader()
        assert isinstance(reader, ocr._TesseractReader)


def test_convert_cumulative_to_weekly_computes_deltas_across_gaps() -> None:
    from scripts.build_dengue_dataset import _convert_cumulative_to_weekly

    cumulative = {
        (2026, 16, "JAWA BARAT"): {
            "year": 2026,
            "week": 16,
            "province": "JAWA BARAT",
            "cases": 16000,
        },
        (2026, 17, "JAWA BARAT"): {
            "year": 2026,
            "week": 17,
            "province": "JAWA BARAT",
            "cases": 18000,
        },
        (2026, 19, "JAWA BARAT"): {
            "year": 2026,
            "week": 19,
            "province": "JAWA BARAT",
            "cases": 21000,
        },
    }
    weekly = _convert_cumulative_to_weekly(cumulative)
    assert weekly[(2026, 16, "JAWA BARAT")]["cases"] == 1000
    assert weekly[(2026, 17, "JAWA BARAT")]["cases"] == 2000
    assert weekly[(2026, 19, "JAWA BARAT")]["cases"] == 1500
