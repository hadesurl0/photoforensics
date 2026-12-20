"""Формирование отчёта эксперта (TXT, JSON; PDF — в report_pdf.py)."""

import json
from datetime import datetime, timezone
from typing import Optional

from .ai_detect import detect
from .analysis import (INFO, WARNING, Finding, analyze, analyze_ai, analyze_pixels,
                       analyze_provenance, scores, verdict, verdict_kind, verdict_level)
from .hashing import file_hashes
from .metadata import extract_metadata, readable

VERSION = "2.0.0"

METHODS = [
    {"key": "hash", "name": "Хэши MD5 / SHA-1 / SHA-256",
     "ref": "ISO/IEC 27037:2012 — фиксация целостности при получении; NIST FIPS 180-4"},
    {"key": "exif", "name": "Анализ метаданных EXIF / XMP / PNG",
     "ref": "SWGDE Best Practices for Image Authentication; CIPA DC-008 (EXIF 2.32)"},
    {"key": "c2pa", "name": "Проверка Content Credentials (C2PA)",
     "ref": "C2PA Technical Specification 2.x; c2pa-rs (CAI); C2PA Trust List"},
    {"key": "ai", "name": "Ансамбль детекторов ИИ",
     "ref": "Park & Owens, Community Forensics, CVPR 2025; Guillaro et al., B-Free, CVPR 2025"},
    {"key": "ela", "name": "Error Level Analysis",
     "ref": "N. Krawetz, «A Picture's Worth…», Hacker Factor, 2007"},
    {"key": "noise", "name": "Карта локального шума",
     "ref": "Mahdian & Saic 2009; Lyu, Pan, Zhang, IJCV 2014 (оценка σ по MAD вейвлет-подполосы)"},
    {"key": "copymove", "name": "Copy-move: SIFT + g2NN + RANSAC",
     "ref": "Amerini et al., IEEE TIFS 2011; Christlein et al., IEEE TIFS 2012"},
]


def _evaluation(models) -> Optional[dict]:
    """Метрики использованной комбинации моделей из eval_results/metrics.json."""
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "eval_results" / "metrics.json"
    if not path.exists() or not models:
        return None
    key = "+".join(k for k in ("commfor", "bfree", "swinv2") if k in models)
    try:
        return json.loads(path.read_text()).get("original", {}).get(key)
    except Exception:
        return None


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def build_report(data: bytes, filename: str, analyzed_at: Optional[datetime] = None,
                 use_ml: bool = False, source: Optional[str] = None, pixels: bool = False,
                 provenance: bool = True, case: Optional[dict] = None,
                 actor: str = "эксперт", models: Optional[tuple] = None) -> dict:
    """Полный анализ файла: хэши, метаданные, C2PA, пиксели, ИИ, выводы.

    Картинки для отчёта (ELA, шум, copy-move) кладутся в report["_images"] —
    этот ключ не попадает в JSON.
    """
    custody = []
    hashes = file_hashes(data)
    custody.append({"time": _now(), "action": "Получение объекта: " + (source or "загрузка файла"),
                    "actor": actor, "sha256": hashes["sha256"]})
    meta = extract_metadata(data)
    ai = detect(data, meta.exif, use_ml=use_ml, models=models)
    prov = None
    if provenance:
        from .provenance import verify
        prov = verify(data)
        if prov.ai_source and not ai.signals:
            ai.signals.append(f"Подписанный манифест C2PA: {prov.ai_source}.")
    px = None
    images = {}
    if pixels:
        from .pixels import analyze as analyze_px
        px = analyze_px(data)
        images = {"ela": px.ela_map, "ela_overlay": px.ela_overlay, "noise": px.noise_map,
                  "copymove": px.copymove_image}
    custody.append({"time": _now(), "action": "Анализ (только чтение копии в памяти)", "actor": "PhotoForensics",
                    "sha256": hashes["sha256"]})
    base = analyze(meta)
    if ai.signals or ai.c2pa:
        base = [Finding("NO_EXIF", INFO, "EXIF нет, но в файле есть другие метаданные (C2PA / XMP).")
                if f.code == "NO_METADATA" else f for f in base]
    findings = base + analyze_provenance(prov) + analyze_ai(ai) + analyze_pixels(px)
    if prov is not None and prov.available and prov.present:
        findings = [f for f in findings if f.code != "C2PA_FOUND"]
    if is_screenshot(data, meta):
        findings.append(Finding(
            "SCREENSHOT", WARNING,
            "Похоже на скриншот: исходные метаданные и подпись C2PA при этом теряются. "
            "Ориентируйтесь на нейросеть-детектор.",
        ))
    recheck = file_hashes(data)
    integrity = recheck == hashes
    custody.append({"time": _now(), "action": "Повторный хэш перед выдачей заключения — "
                    + ("совпадает" if integrity else "НЕ СОВПАДАЕТ"), "actor": "PhotoForensics",
                    "sha256": recheck["sha256"]})
    used = {"hash", "exif"} | ({"c2pa"} if provenance else set()) | ({"ai"} if ai.ml_probability is not None else set()) \
        | ({"ela", "noise", "copymove"} if pixels else set())
    return {
        "tool": "PhotoForensics",
        "version": VERSION,
        "analyzed_at": (analyzed_at or datetime.now()).isoformat(timespec="seconds"),
        "source": source,
        "case": case or {},
        "custody": custody,
        "integrity_ok": integrity,
        "methods": [m for m in METHODS if m["key"] in used],
        "provenance": prov.to_dict() if prov is not None else None,
        "pixels": px.to_dict() if px is not None else None,
        "verdict_level": verdict_level(findings),
        "verdict_kind": verdict_kind(findings),
        "scores": scores(findings, ai.ml_probability),
        "evaluation": _evaluation(list(ai.ml_scores)) if ai.ml_scores else None,
        "_images": images,
        "file": {
            "name": filename,
            "size_bytes": len(data),
            "format": meta.format,
            "resolution": f"{meta.width}x{meta.height}",
        },
        "hashes": file_hashes(data),
        "summary": {
            "device": meta.device,
            "software": meta.software,
            "date_taken": meta.date_taken,
            "date_modified": meta.date_modified,
            "latitude": meta.latitude,
            "longitude": meta.longitude,
        },
        "ai": ai.to_dict(),
        "findings": [f.__dict__ for f in findings],
        "verdict": verdict(findings),
        "exif": {k: readable(v) for k, v in meta.exif.items()},
        "gps": {k: readable(v) for k, v in meta.gps.items()},
        "text": {k: (v if len(v) <= 2000 else v[:2000] + "…") for k, v in meta.text.items()},
    }


def is_screenshot(data: bytes, meta) -> bool:
    """iPhone, Mac и Android помечают скриншоты словом Screenshot в XMP/EXIF."""
    texts = list(meta.text.values()) + [str(meta.exif.get(k, "")) for k in ("UserComment", "ImageDescription", "Software")]
    if any("screenshot" in t.lower() for t in texts):
        return True
    return b"Screenshot" in data[:262144]


def report_to_json(report: dict) -> str:
    return json.dumps({k: v for k, v in report.items() if not k.startswith("_")}, ensure_ascii=False, indent=2)


def report_to_text(report: dict) -> str:
    f = report["file"]
    s = report["summary"]
    h = report["hashes"]
    lines = [
        "ОТЧЁТ КРИМИНАЛИСТИЧЕСКОГО АНАЛИЗА ФОТО",
        "=" * 40,
        f"Дата анализа:   {report['analyzed_at']}",
        f"Файл:           {f['name']}",
        f"Источник:       {report.get('source') or 'загружен вручную'}",
        f"Размер:         {f['size_bytes']} байт",
        f"Формат:         {f['format']}",
        f"Разрешение:     {f['resolution']}",
        "",
        "ЦИФРОВОЙ ОТПЕЧАТОК",
        f"MD5:            {h['md5']}",
        f"SHA-1:          {h['sha1']}",
        f"SHA-256:        {h['sha256']}",
        "",
        "МЕТАДАННЫЕ",
        f"Устройство:     {s['device'] or '—'}",
        f"Программа:      {s['software'] or '—'}",
        f"Дата съёмки:    {s['date_taken'] or '—'}",
        f"Дата изменения: {s['date_modified'] or '—'}",
    ]
    if s["latitude"] is not None:
        lines.append(f"GPS:            {s['latitude']}, {s['longitude']}")
    ai = report.get("ai") or {}
    lines += ["", "ПРОВЕРКА НА ИИ-ГЕНЕРАЦИЮ"]
    lines.append(f"Следы в метаданных: {'да' if ai.get('signals') else 'нет'}"
                 + (f" ({ai['generator']})" if ai.get("generator") else ""))
    lines.append(f"Content Credentials (C2PA): {'есть' if ai.get('c2pa') else 'нет'}")
    if ai.get("ml_probability") is not None:
        lines.append(f"Ансамбль детекторов: {round(ai['ml_probability'] * 100)}% — {ai.get('ml_scale')} "
                     f"({ai.get('ml_model')})")
    else:
        lines.append("Нейросеть-детектор: не запускался")
    prov = report.get("provenance")
    if prov:
        lines.append(f"Проверка подписи C2PA: {prov['verdict']}")
        if prov.get("signer"):
            lines.append(f"  Подписант: {prov['signer']} / {prov.get('issuer') or '—'}, {prov.get('signed_at') or ''}")
    px = report.get("pixels")
    if px:
        lines += ["", "АНАЛИЗ ПИКСЕЛЕЙ",
                  f"ELA: выброс {px['ela_score']} σ, доля блоков {px['ela_hot_share'] * 100:.1f}%",
                  f"Copy-move: {px['copymove_inliers']} согласованных пар — "
                  + ("найдено" if px["copymove_found"] else "нет"),
                  f"Качество JPEG: {px.get('jpeg_quality') or '—'}"]
    lines += ["", "ВЫВОДЫ"]
    lines += [f"- [{x['level'].upper()}] {x['message']}" for x in report["findings"]] or ["- нет"]
    lines += ["", f"ИТОГ: {report['verdict']}"]
    if report.get("custody"):
        lines += ["", "ЦЕПОЧКА ХРАНЕНИЯ"] + [f"{e['time']}  {e['action']}" for e in report["custody"]]
    return "\n".join(lines)
