"""Тесты версии 2: C2PA, пиксели, PDF, метрики оценки."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
sys.path.insert(0, str(ROOT / "scripts"))

from forensics import provenance  # noqa: E402
from forensics.pixels import analyze as analyze_pixels  # noqa: E402
from forensics.report import build_report, report_to_json, report_to_text  # noqa: E402

needs_c2pa = pytest.mark.skipif(not provenance.sdk_available(), reason="нет c2pa-python")
needs_cv = pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="нет OpenCV")


def read(name):
    p = SAMPLES / name
    if not p.exists():
        pytest.skip(f"нет {name}")
    return p.read_bytes()


@needs_c2pa
def test_c2pa_trusted():
    r = provenance.verify(read("demo_c2pa_trusted.jpg"))
    assert r.present and r.state == "Trusted"
    assert r.issuer == "Adobe Inc."


@needs_c2pa
def test_c2pa_tampered_detected():
    r = provenance.verify(read("demo_c2pa_tampered.jpg"))
    assert r.state == "Invalid"
    assert any("dataHash.mismatch" in f for f in r.failures)
    rep = build_report(read("demo_c2pa_tampered.jpg"), "x.jpg")
    assert "C2PA_INVALID" in {f["code"] for f in rep["findings"]}
    assert rep["verdict_level"] == "red"


@needs_c2pa
def test_no_c2pa():
    r = provenance.verify(read("demo_fake.jpg"))
    assert r.available and not r.present


@needs_cv
def test_copy_move_found():
    r = analyze_pixels(read("demo_copymove.jpg"))
    assert r.copymove_found
    assert r.ela_map is not None and r.noise_map is not None


@needs_cv
def test_clean_has_no_copy_move():
    r = analyze_pixels(read("demo_fake.jpg"))
    assert not r.copymove_found
    assert r.jpeg_quality is not None


def test_non_jpeg_ela_not_applicable():
    r = analyze_pixels(read("demo_ai_sd.png"), do_copymove=False)
    assert not r.ela_applicable and not r.ela_suspicious


def test_report_custody_and_pdf():
    data = read("demo_copymove.jpg")
    rep = build_report(data, "cm.jpg", pixels=True, case={"case_id": "T-1", "examiner": "Тест"})
    assert rep["integrity_ok"]
    assert len(rep["custody"]) == 3
    assert "_images" not in report_to_json(rep)
    assert "ЦЕПОЧКА ХРАНЕНИЯ" in report_to_text(rep)
    from forensics.report_pdf import build_pdf
    try:
        pdf = build_pdf(rep, rep["_images"])
    except RuntimeError as e:  # нет шрифта с кириллицей в системе
        pytest.skip(str(e))
    assert pdf[:4] == b"%PDF" and len(pdf) > 10_000


def test_metrics_math():
    from evaluate import metrics
    m = metrics([1, 1, 0, 0], [0.9, 0.4, 0.2, 0.6])
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["roc_auc"] == 0.75
    perfect = metrics([1, 0], [0.8, 0.1])
    assert perfect["f1"] == 1.0 and perfect["roc_auc"] == 1.0
