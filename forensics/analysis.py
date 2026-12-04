"""Правила, которые превращают метаданные в выводы эксперта."""

from dataclasses import dataclass
from typing import List

from .ai_detect import AIResult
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


AI_HIGH = 0.7
AI_LOW = 0.3


def analyze_ai(ai: AIResult) -> List[Finding]:
    """Выводы по признакам генерации нейросетью."""
    findings: List[Finding] = []
    for sig in ai.signals:
        findings.append(Finding("AI_METADATA", WARNING, f"Признак ИИ-генерации: {sig}"))
    if ai.c2pa and not ai.signals:
        findings.append(Finding(
            "C2PA_FOUND", INFO,
            "Есть Content Credentials (C2PA) — история создания файла записана. "
            "Проверить подпись можно на contentcredentials.org/verify.",
        ))
    p = ai.ml_probability
    if p is not None:
        pct = round(p * 100)
        if p >= AI_HIGH:
            findings.append(Finding("AI_MODEL_HIGH", WARNING,
                                    f"Нейросеть-детектор: вероятность ИИ-генерации {pct}% — высокая."))
        elif p >= AI_LOW:
            findings.append(Finding("AI_MODEL_UNSURE", INFO,
                                    f"Нейросеть-детектор: вероятность ИИ-генерации {pct}% — модель не уверена."))
        else:
            findings.append(Finding("AI_MODEL_LOW", INFO,
                                    f"Нейросеть-детектор: вероятность ИИ-генерации {pct}% — похоже на настоящее фото."))
    if p is not None and ai.small_image:
        findings.append(Finding("AI_MODEL_SMALL", INFO,
                                "Изображение меньше 256 px — оценка нейросети ненадёжна."))
    if ai.ml_error:
        findings.append(Finding("AI_MODEL_ERROR", INFO, f"Нейросетевая проверка не выполнена: {ai.ml_error}"))
    return findings


def verdict(findings: List[Finding]) -> str:
    """Короткий итог для шапки отчёта."""
    codes = {f.code for f in findings}
    if codes & {"AI_METADATA", "AI_MODEL_HIGH"}:
        return "Обнаружены признаки генерации нейросетью — изображение, вероятно, не является фотографией."
    if "SCREENSHOT" in codes:
        return "Это скриншот: происхождение изображения скрыто, нужна проверка нейросетью."
    if any(f.level == WARNING for f in findings):
        return "Есть признаки вмешательства или потери данных — требуется дополнительная проверка."
    return "Признаков редактирования по метаданным не обнаружено."
