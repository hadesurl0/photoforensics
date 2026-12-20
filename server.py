"""PhotoForensics — REST API + веб-интерфейс (FastAPI).

Запуск:  uvicorn server:app --port 8000   →  http://localhost:8000
Документация API (Swagger): http://localhost:8000/docs
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from forensics import FetchError, __version__, build_report, fetch_image, report_to_json, report_to_text
from forensics import detectors
from forensics.ai_detect import ml_available
from forensics.hashing import file_hashes
from forensics.provenance import sdk_available
from forensics.report_pdf import build_pdf

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
SAMPLES = ROOT / "samples"
METRICS = ROOT / "eval_results"
MAX_BYTES = 50 * 1024 * 1024
EXAMPLES = [
    ("demo_c2pa_trusted.jpg", "Подпись C2PA", "доверенная подпись Adobe"),
    ("demo_c2pa_tampered.jpg", "Взлом C2PA", "пиксели изменены после подписи"),
    ("demo_copymove.jpg", "Copy-move", "клон фрагмента в кадре"),
    ("demo_fake.jpg", "Photoshop + GPS", "EXIF выдаёт редактор"),
    ("demo_ai_sd.png", "Stable Diffusion", "параметры генерации в PNG"),
    ("demo_ai_xmp.jpg", "Метка «ИИ»", "IPTC trainedAlgorithmicMedia"),
]

app = FastAPI(title="PhotoForensics API", version=__version__,
              description="Криминалистический анализ изображений: метаданные, C2PA, пиксели, детектор ИИ, PDF.")

# простой LRU-кэш результатов: ключ — SHA-256 + опции
_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_LOCK = threading.Lock()


def _ensure_samples():
    if not (SAMPLES / "demo_copymove.jpg").exists():
        try:
            import runpy
            runpy.run_path(str(ROOT / "scripts" / "make_samples.py"), run_name="__main__")
        except Exception:
            pass


def _data_url(img: Optional[Image.Image], fmt="JPEG", max_side=1400) -> Optional[str]:
    if img is None:
        return None
    img = img.convert("RGB")
    k = max_side / max(img.size)
    if k < 1:
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, fmt, quality=88)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def _analyze(data: bytes, name: str, source: Optional[str], use_ml: bool, pixels: bool) -> dict:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Файл больше 50 МБ")
    key = f"{file_hashes(data)['sha256']}:{int(use_ml)}:{int(pixels)}:{source or ''}"
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    try:
        rep = build_report(data, name, use_ml=use_ml and ml_available(), source=source, pixels=pixels)
    except HTTPException:
        raise
    except Exception as e:  # битый файл
        raise HTTPException(422, f"Файл не распознан как изображение: {e}")
    original = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    imgs = dict(rep.get("_images") or {})
    imgs["original"] = original
    rep["_images"] = imgs
    rep["_data"] = data
    with _LOCK:
        _CACHE[key] = rep
        while len(_CACHE) > 24:
            _CACHE.popitem(last=False)
    return rep


def _public(rep: dict, key: str) -> dict:
    out = json.loads(report_to_json(rep))
    imgs = rep.get("_images") or {}
    out["images"] = {k: _data_url(v, max_side=1600 if k == "original" else 1400)
                     for k, v in imgs.items() if v is not None}
    out["key"] = key
    return out


# ------------------------------------------------------------------ API
@app.get("/api/health")
def health():
    return {"ok": True, "version": __version__, "ml": ml_available(), "c2pa": sdk_available(),
            "detectors": list(detectors.DEFAULT_ENSEMBLE),
            "detector_info": {k: v.__dict__ for k, v in detectors.INFO.items()}}


@app.get("/api/samples")
def samples():
    _ensure_samples()
    return [{"file": f, "title": t, "desc": d, "url": f"/api/samples/{f}"}
            for f, t, d in EXAMPLES if (SAMPLES / f).exists()]


@app.get("/api/samples/{name}")
def sample_file(name: str):
    if name not in {e[0] for e in EXAMPLES}:
        raise HTTPException(404)
    _ensure_samples()
    return FileResponse(SAMPLES / name)


@app.get("/api/metrics")
def metrics():
    out = {}
    for f in ("metrics.json", "pixels.json", "detector_v3.json"):
        p = METRICS / f
        if p.exists():
            out[f.split(".")[0]] = json.loads(p.read_text())
    return out


@app.post("/api/analyze")
async def analyze(file: Optional[UploadFile] = File(None), url: Optional[str] = Form(None),
                  sample: Optional[str] = Form(None), ml: bool = Form(True), pixels: bool = Form(True)):
    """Анализ одного изображения: файл, ссылка или пример из набора."""
    source = None
    if file is not None:
        data, name = await file.read(), file.filename or "upload"
    elif url:
        try:
            data, name, source = fetch_image(url)
        except FetchError as e:
            raise HTTPException(400, str(e))
    elif sample:
        if sample not in {e[0] for e in EXAMPLES}:
            raise HTTPException(404, "Нет такого примера")
        _ensure_samples()
        data, name, source = (SAMPLES / sample).read_bytes(), sample, "пример из набора"
    else:
        raise HTTPException(400, "Нужен file, url или sample")
    rep = _analyze(data, name, source, ml, pixels)
    key = f"{rep['hashes']['sha256']}:{int(ml)}:{int(pixels)}:{source or ''}"
    return JSONResponse(_public(rep, key))


def _cached(key: str) -> dict:
    with _LOCK:
        rep = _CACHE.get(key)
    if rep is None:
        raise HTTPException(404, "Результат устарел — проанализируйте файл заново")
    return rep


@app.post("/api/report/{fmt}")
def report(fmt: str, key: str = Form(...), case_id: str = Form(""), examiner: str = Form(""),
           organization: str = Form(""), question: str = Form("")):
    """Заключение по уже проанализированному файлу: pdf / json / txt."""
    rep = dict(_cached(key))
    case = {"case_id": case_id, "examiner": examiner, "organization": organization, "question": question}
    rep["case"] = case
    base = (case_id or rep["hashes"]["sha256"][:12]).replace("/", "-")
    if fmt == "pdf":
        pdf = build_pdf(rep, rep.get("_images") or {}, case)
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="zakluchenie_{base}.pdf"'})
    if fmt == "json":
        return Response(report_to_json(rep), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{base}.json"'})
    if fmt == "txt":
        return Response(report_to_text(rep), media_type="text/plain; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{base}.txt"'})
    raise HTTPException(404)


@app.post("/api/heatmap")
def heatmap(key: str = Form(...)):
    """Карта «где модель видит ИИ» — отдельно, по кнопке: 9 окон через энкодер, на CPU 10–20 с."""
    rep = _cached(key)
    from forensics import pfdetect
    if not (ml_available() and pfdetect.available()):
        raise HTTPException(503, "Детектор PF-Detect не установлен")
    imgs = rep.get("_images") or {}
    if "ai_heatmap" not in imgs:
        hm, grid = pfdetect.heatmap(imgs["original"])
        imgs["ai_heatmap"] = hm
        rep["ai_heatmap_grid"] = grid
        rep["_images"] = imgs
    return {"image": _data_url(imgs["ai_heatmap"]), "grid": rep.get("ai_heatmap_grid")}


# ------------------------------------------------------------------ веб-интерфейс
@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


if WEB.exists():
    app.mount("/web", StaticFiles(directory=WEB), name="web")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
