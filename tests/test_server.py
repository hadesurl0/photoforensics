import io

import pytest
from PIL import Image

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402

client = TestClient(server.app)


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 30, 200)).save(buf, "PNG")
    return buf.getvalue()


def test_health_and_index():
    h = client.get("/api/health").json()
    assert h["ok"] and "detectors" in h
    assert client.get("/").status_code == 200


def test_analyze_and_reports():
    r = client.post("/api/analyze", files={"file": ("x.png", _png(), "image/png")},
                    data={"ml": "false", "pixels": "true"})
    assert r.status_code == 200
    d = r.json()
    assert d["key"] and d["images"]["original"].startswith("data:image/")
    for fmt in ("json", "txt", "pdf"):
        rep = client.post(f"/api/report/{fmt}", data={"key": d["key"], "case": "T-1"})
        assert rep.status_code == 200 and len(rep.content) > 100


def test_bad_file():
    r = client.post("/api/analyze", files={"file": ("x.png", b"not an image", "image/png")},
                    data={"ml": "false"})
    assert r.status_code == 422
