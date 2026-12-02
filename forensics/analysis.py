"""Правила, которые превращают метаданные в выводы эксперта."""

from dataclasses import dataclass
from typing import List

from .metadata import PhotoMetadata

EDITORS = [
    "photoshop", "gimp", "lightroom", "snapseed", "picsart", "canva",
    "facetune", "pixlr", "affinity", "illustrator", "vsco", "meitu",
]

INFO = "info"
WARNING = "warning"


@dataclass
class Finding:
    code: str
    level: str
    message: str


def analyze(meta: PhotoMetadata) -> List[Finding]:
    """Возвращает список выводов по метаданным."""
    findings: List[Finding] = []

    if not meta.has_metadata:
        findings.append(Finding(
            "NO_METADATA", WARNING,
            "Метаданные отсутствуют — фото, вероятно, прошло через мессенджер/соцсеть "
            "или их удалили намеренно.",
        ))
        return findings

    soft = (meta.software or "").lower()
    if any(e in soft for e in EDITORS):
        findings.append(Finding(
            "EDITED", WARNING, f"Фото обработано в редакторе: {meta.software}.",
        ))

    if meta.date_taken and meta.date_modified and meta.date_taken != meta.date_modified:
        findings.append(Finding(
            "MODIFIED_AFTER_CAPTURE", WARNING,
            f"Файл изменён после съёмки: снято {meta.date_taken}, изменено {meta.date_modified}.",
        ))

    if not meta.device:
        findings.append(Finding(
            "NO_DEVICE", INFO, "Модель устройства не указана — источник съёмки не установлен.",
        ))

    if meta.has_gps:
        findings.append(Finding(
            "GPS_FOUND", INFO,
            f"Найдены GPS-координаты места съёмки: {meta.latitude}, {meta.longitude}.",
        ))

    return findings


def verdict(findings: List[Finding]) -> str:
    """Короткий итог для шапки отчёта."""
    if any(f.level == WARNING for f in findings):
        return "Есть признаки вмешательства или потери данных — требуется дополнительная проверка."
    return "Признаков редактирования по метаданным не обнаружено."
