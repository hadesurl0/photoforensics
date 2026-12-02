"""Формирование отчёта эксперта (TXT и JSON)."""

import json
from datetime import datetime
from typing import Optional

from .analysis import analyze, verdict
from .hashing import file_hashes
from .metadata import extract_metadata, readable


def build_report(data: bytes, filename: str, analyzed_at: Optional[datetime] = None) -> dict:
    """Полный анализ файла: хэши, метаданные, выводы."""
    meta = extract_metadata(data)
    findings = analyze(meta)
    return {
        "tool": "PhotoForensics",
        "analyzed_at": (analyzed_at or datetime.now()).isoformat(timespec="seconds"),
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
        "findings": [f.__dict__ for f in findings],
        "verdict": verdict(findings),
        "exif": {k: readable(v) for k, v in meta.exif.items()},
        "gps": {k: readable(v) for k, v in meta.gps.items()},
    }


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
    lines += ["", "ВЫВОДЫ"]
    lines += [f"- [{x['level'].upper()}] {x['message']}" for x in report["findings"]] or ["- нет"]
    lines += ["", f"ИТОГ: {report['verdict']}"]
    return "\n".join(lines)
