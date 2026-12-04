"""Формирование отчёта эксперта (TXT и JSON)."""

import json
from datetime import datetime
from typing import Optional

from .ai_detect import detect
from .analysis import INFO, WARNING, Finding, analyze, analyze_ai, verdict
from .hashing import file_hashes
from .metadata import extract_metadata, readable


def build_report(data: bytes, filename: str, analyzed_at: Optional[datetime] = None,
                 use_ml: bool = False, source: Optional[str] = None) -> dict:
    """Полный анализ файла: хэши, метаданные, признаки ИИ, выводы."""
    meta = extract_metadata(data)
    ai = detect(data, meta.exif, use_ml=use_ml)
    base = analyze(meta)
    if ai.signals or ai.c2pa:
        base = [Finding("NO_EXIF", INFO, "EXIF нет, но в файле есть другие метаданные (C2PA / XMP).")
                if f.code == "NO_METADATA" else f for f in base]
    findings = base + analyze_ai(ai)
    if is_screenshot(data, meta):
        findings.append(Finding(
            "SCREENSHOT", WARNING,
            "Похоже на скриншот: исходные метаданные и подпись C2PA при этом теряются. "
            "Ориентируйтесь на нейросеть-детектор.",
        ))
    return {
        "tool": "PhotoForensics",
        "analyzed_at": (analyzed_at or datetime.now()).isoformat(timespec="seconds"),
        "source": source,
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
    return json.dumps(report, ensure_ascii=False, indent=2)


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
        lines.append(f"Нейросеть-детектор: {round(ai['ml_probability'] * 100)}% ({ai.get('ml_model')})")
    else:
        lines.append("Нейросеть-детектор: не запускался")
    lines += ["", "ВЫВОДЫ"]
    lines += [f"- [{x['level'].upper()}] {x['message']}" for x in report["findings"]] or ["- нет"]
    lines += ["", f"ИТОГ: {report['verdict']}"]
    return "\n".join(lines)
