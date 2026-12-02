import json
from pathlib import Path

import pytest

from forensics import analyze, build_report, extract_metadata, file_hashes, report_to_json, report_to_text
from forensics.__main__ import main
from forensics.metadata import to_degrees

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture
def fake():
    return (SAMPLES / "demo_fake.jpg").read_bytes()


@pytest.fixture
def clean():
    return (SAMPLES / "demo_clean.jpg").read_bytes()


def codes(data):
    return {f.code for f in analyze(extract_metadata(data))}


def test_hash_known_value():
    assert file_hashes(b"abc")["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert file_hashes(b"abc")["md5"] == "900150983cd24fb0d6963f7d28e17f72"


def test_hash_changes_on_one_byte(fake):
    changed = fake[:-1] + bytes([fake[-1] ^ 1])
    assert file_hashes(fake)["sha256"] != file_hashes(changed)["sha256"]


def test_gps_conversion():
    assert to_degrees((43, 14, 36), "N") == 43.243333
    assert to_degrees((76, 53, 24), "W") == -76.89


def test_fake_metadata(fake):
    meta = extract_metadata(fake)
    assert meta.device == "Apple iPhone 13"
    assert meta.software == "Adobe Photoshop 25.0"
    assert meta.date_taken == "2026:11:15 14:32:10"
    assert meta.has_gps
    assert round(meta.latitude, 2) == 43.24


def test_fake_findings(fake):
    assert {"EDITED", "MODIFIED_AFTER_CAPTURE", "GPS_FOUND"} <= codes(fake)


def test_clean_has_no_metadata(clean):
    assert codes(clean) == {"NO_METADATA"}


def test_report_formats(fake):
    report = build_report(fake, "demo_fake.jpg")
    assert json.loads(report_to_json(report))["file"]["name"] == "demo_fake.jpg"
    text = report_to_text(report)
    assert "SHA-256" in text and "Photoshop" in text


def test_cli(capsys):
    assert main([str(SAMPLES / "demo_fake.jpg")]) == 0
    assert "ОТЧЁТ" in capsys.readouterr().out
    assert main(["no_such_file.jpg"]) == 1
