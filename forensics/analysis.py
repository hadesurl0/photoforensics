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
            "Есть Content Credentials (C2PA) — история создания файла записана.",
        ))
    p = ai.ml_probability
    if p is not None:
        pct = round(p * 100)
        from .ai_detect import scale_label
        label = scale_label(p)
        if p >= AI_HIGH:
            findings.append(Finding("AI_MODEL_HIGH", WARNING,
                                    f"Ансамбль детекторов ИИ: {pct}% — {label}."))
        elif p >= AI_LOW:
            findings.append(Finding("AI_MODEL_UNSURE", INFO,
                                    f"Ансамбль детекторов ИИ: {pct}% — {label}."))
        else:
            findings.append(Finding("AI_MODEL_LOW", INFO,
                                    f"Ансамбль детекторов ИИ: {pct}% — {label}."))
    if p is not None and ai.small_image:
        findings.append(Finding("AI_MODEL_SMALL", INFO,
                                "Изображение меньше 256 px — оценка нейросети ненадёжна."))
    if ai.ml_error:
        findings.append(Finding("AI_MODEL_ERROR", INFO, f"Нейросетевая проверка не выполнена: {ai.ml_error}"))
    return findings


def analyze_provenance(prov) -> List[Finding]:
    """Выводы по криптографической проверке C2PA."""
    if prov is None or not prov.available or not prov.present:
        return []
    who = prov.signer or "неизвестный подписант"
    if prov.issuer:
        who += f" (сертификат: {prov.issuer})"
    when = f", подписано {prov.signed_at[:19].replace('T', ' ')}" if prov.signed_at else ""
    out: List[Finding] = []
    if prov.state == "Trusted":
        out.append(Finding("C2PA_TRUSTED", INFO, f"Подпись C2PA проверена и доверенная: {who}{when}."))
    elif prov.state == "Valid":
        out.append(Finding("C2PA_UNTRUSTED", WARNING,
                           f"Подпись C2PA математически верна, но подписант не в списке доверия C2PA: {who}{when}."))
    else:
        why = "; ".join(f.split(" — ")[-1] for f in prov.failures if "untrusted" not in f) or prov.error or ""
        out.append(Finding("C2PA_INVALID", WARNING,
                           "Content Credentials не прошли проверку — файл изменён после подписи или манифест "
                           f"подделан{': ' + why if why else ''}."))
    if prov.ai_source:
        out.append(Finding("C2PA_AI", WARNING, f"Манифест C2PA прямо указывает: {prov.ai_source}."))
    return out


def analyze_pixels(px) -> List[Finding]:
    """Выводы по анализу пикселей."""
    if px is None:
        return []
    out: List[Finding] = []
    if px.copymove_found:
        out.append(Finding("COPY_MOVE", WARNING,
                           f"Найдено клонирование фрагментов (copy-move): {px.copymove_inliers} пар "
                           "ключевых точек SIFT подчиняются одному сдвигу — часть кадра скопирована."))
    if px.ela_suspicious:
        out.append(Finding("ELA_HOTSPOT", WARNING,
                           "ELA: есть область с резко иным уровнем ошибки сжатия — возможна вставка фрагмента."))
    if px.jpeg_quality:
        out.append(Finding("JPEG_QUALITY", INFO, f"Качество JPEG по таблицам квантования ≈ {px.jpeg_quality}."))
    return out


TAMPER = {"COPY_MOVE", "ELA_HOTSPOT", "C2PA_INVALID"}
AI_CODES = {"AI_METADATA", "AI_MODEL_HIGH", "C2PA_AI"}


def verdict_level(findings: List[Finding]) -> str:
    codes = {f.code for f in findings}
    if codes & (AI_CODES | TAMPER):
        return "red"
    if any(f.level == WARNING for f in findings):
        return "orange"
    return "green"


def verdict(findings: List[Finding]) -> str:
    """Короткий итог для шапки отчёта."""
    codes = {f.code for f in findings}
    if codes & AI_CODES:
        return "Обнаружены признаки генерации нейросетью — изображение, вероятно, не является фотографией."
    if codes & TAMPER:
        return "Обнаружены следы монтажа — изображение изменялось после создания."
    if "SCREENSHOT" in codes:
        return "Это скриншот: происхождение изображения скрыто, нужна проверка нейросетью."
    if any(f.level == WARNING for f in findings):
        return "Есть признаки вмешательства или потери данных — требуется дополнительная проверка."
    if "C2PA_TRUSTED" in codes:
        return "Происхождение подтверждено доверенной подписью C2PA, следов монтажа не найдено."
    return "Признаков редактирования и генерации не обнаружено."
