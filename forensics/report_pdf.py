"""PDF-заключение эксперта.

Структура повторяет то, что требуют руководства по цифровым доказательствам:
* ISO/IEC 27037:2012 — идентификация объекта, фиксация хэшей при получении,
  непрерывная цепочка хранения (chain of custody);
* SWGDE Best Practices for Image Authentication — перечень применённых методов,
  версии инструментов, результаты по каждому методу, ограничения;
* ENFSI Guideline for Evaluative Reporting (2015) — вывод словесной шкалой
  силы признаков, а не «да/нет».
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

FONTS = Path(__file__).with_name("fonts")
# Шрифты с кириллицей: свои (forensics/fonts) → macOS → Linux (fonts-dejavu) → Windows
FONT_CANDIDATES = [
    (FONTS / "DejaVuSans.ttf", FONTS / "DejaVuSans-Bold.ttf", FONTS / "DejaVuSansMono.ttf"),
    (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
     Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")),
    (Path("/System/Library/Fonts/Supplemental/Arial.ttf"), Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
     Path("/System/Library/Fonts/Supplemental/Courier New.ttf")),
    (Path("/Library/Fonts/Arial Unicode.ttf"), Path("/Library/Fonts/Arial Unicode.ttf"),
     Path("/Library/Fonts/Arial Unicode.ttf")),
    (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf"), Path("C:/Windows/Fonts/cour.ttf")),
]
ACCENT = colors.HexColor("#007AFF")
INK = colors.HexColor("#16181D")
MUTED = colors.HexColor("#6B7280")
LINE = colors.HexColor("#E5E7EB")
RED = colors.HexColor("#E5484D")
ORANGE = colors.HexColor("#F59E0B")
GREEN = colors.HexColor("#22A06B")

_registered = False


def _fonts():
    global _registered
    if _registered:
        return
    regular, bold, mono = next((c for c in FONT_CANDIDATES if c[0].exists() and c[1].exists()), (None,) * 3)
    if regular is None:
        raise RuntimeError("Не найден шрифт с кириллицей: положите DejaVuSans.ttf и DejaVuSans-Bold.ttf "
                           "в forensics/fonts/ или установите fonts-dejavu")
    pdfmetrics.registerFont(TTFont("PF", str(regular)))
    pdfmetrics.registerFont(TTFont("PF-B", str(bold)))
    pdfmetrics.registerFont(TTFont("PF-M", str(mono if mono.exists() else regular)))
    pdfmetrics.registerFontFamily("PF", normal="PF", bold="PF-B", italic="PF", boldItalic="PF-B")
    _registered = True


def _styles():
    base = dict(fontName="PF", textColor=INK, leading=13, fontSize=9.5, alignment=TA_LEFT)
    return {
        "title": ParagraphStyle("t", **{**base, "fontName": "PF-B", "fontSize": 17, "leading": 21}),
        "sub": ParagraphStyle("s", **{**base, "textColor": MUTED, "fontSize": 9}),
        "h": ParagraphStyle("h", **{**base, "fontName": "PF-B", "fontSize": 11.5, "leading": 15,
                                    "textColor": ACCENT, "spaceBefore": 10, "spaceAfter": 4}),
        "p": ParagraphStyle("p", **base),
        "small": ParagraphStyle("sm", **{**base, "fontSize": 8, "leading": 10.5, "textColor": MUTED}),
        "mono": ParagraphStyle("m", **{**base, "fontName": "PF-M", "fontSize": 7.6, "leading": 10}),
        "verdict": ParagraphStyle("v", **{**base, "fontName": "PF-B", "fontSize": 11, "leading": 15,
                                          "textColor": colors.white}),
    }


def _esc(x) -> str:
    return (str(x) if x is not None else "—").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _kv(rows, st, widths=(48 * mm, 122 * mm)):
    data = [[Paragraph(f"<b>{_esc(k)}</b>", st["p"]), Paragraph(v if isinstance(v, str) and v.startswith("<")
                                                                 else _esc(v), st["p"])] for k, v in rows]
    t = Table(data, colWidths=widths)
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t


def _img(pil, width_mm):
    if pil is None:
        return None
    pil = pil.convert("RGB")
    k = 1400 / max(pil.size)
    if k < 1:
        pil = pil.resize((round(pil.width * k), round(pil.height * k)))
    buf = io.BytesIO()
    pil.save(buf, "JPEG", quality=85)
    buf.seek(0)
    w = width_mm * mm
    return RLImage(buf, width=w, height=w * pil.height / pil.width)


def _verdict_color(report) -> colors.Color:
    level = report.get("verdict_level")
    return {"red": RED, "orange": ORANGE, "green": GREEN}.get(level, ACCENT)


def build_pdf(report: dict, images: Optional[dict] = None, case: Optional[dict] = None) -> bytes:
    """report — словарь из build_report; images — PIL-картинки (original, ela, noise, copymove)."""
    _fonts()
    st = _styles()
    images = images or {}
    case = case or report.get("case") or {}
    buf = io.BytesIO()
    created = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def on_page(canv, doc):
        canv.saveState()
        canv.setFont("PF", 7.5)
        canv.setFillColor(MUTED)
        canv.drawString(18 * mm, 10 * mm, f"PhotoForensics · заключение по делу {case.get('case_id') or 'б/н'} · "
                                          f"SHA-256 объекта {report['hashes']['sha256'][:16]}…")
        canv.drawRightString(192 * mm, 10 * mm, f"стр. {doc.page}")
        canv.setStrokeColor(ACCENT)
        canv.setLineWidth(2)
        canv.line(18 * mm, 287 * mm, 192 * mm, 287 * mm)
        canv.restoreState()

    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"Заключение {case.get('case_id') or ''}", author=case.get("examiner") or "")
    f = report["file"]
    h = report["hashes"]
    s = report["summary"]
    el = []
    el += [Paragraph("ЗАКЛЮЧЕНИЕ ПО ТЕХНИЧЕСКОМУ ИССЛЕДОВАНИЮ ИЗОБРАЖЕНИЯ", st["title"]),
           Paragraph(f"Сформировано {created} · PhotoForensics {report.get('version', '')}", st["sub"]),
           Spacer(1, 6)]

    vt = Table([[Paragraph(_esc(report["verdict"]), st["verdict"])]], colWidths=[174 * mm])
    vt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), _verdict_color(report)),
                            ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                            ("LEFTPADDING", (0, 0), (-1, -1), 10)]))
    el += [vt, Spacer(1, 4)]

    el.append(Paragraph("1. Реквизиты исследования", st["h"]))
    el.append(_kv([
        ("Номер дела", case.get("case_id") or "—"),
        ("Эксперт", case.get("examiner") or "—"),
        ("Организация", case.get("organization") or "—"),
        ("Вопрос эксперту", case.get("question") or "Является ли изображение подлинной фотографией, "
                                                    "подвергалось ли оно редактированию или генерации ИИ?"),
        ("Дата и время анализа", report["analyzed_at"]),
    ], st))

    el.append(Paragraph("2. Объект исследования", st["h"]))
    obj = _kv([
        ("Имя файла", f["name"]),
        ("Источник получения", report.get("source") or "загружен экспертом вручную"),
        ("Размер", f"{f['size_bytes']:,} байт".replace(",", " ")),
        ("Формат / разрешение", f"{f['format']} · {f['resolution']}"),
        ("MD5", f"<font name='PF-M' size='8'>{h['md5']}</font>"),
        ("SHA-1", f"<font name='PF-M' size='8'>{h['sha1']}</font>"),
        ("SHA-256", f"<font name='PF-M' size='8'>{h['sha256']}</font>"),
        ("Контроль целостности", "Хэши вычислены при получении и повторно перед выдачей заключения — "
                                 + ("совпадают." if report.get("integrity_ok", True) else "НЕ СОВПАДАЮТ.")),
    ], st, widths=(30 * mm, 92 * mm))
    orig = _img(images.get("original"), 48)
    if orig:
        t = Table([[obj, orig]], colWidths=[124 * mm, 50 * mm])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (1, 0), (1, 0), 4)]))
        el.append(t)
    else:
        el.append(obj)

    el.append(Paragraph("3. Применённые методы и инструменты", st["h"]))
    methods = report.get("methods") or []
    mt = Table([[Paragraph("<b>Метод</b>", st["p"]), Paragraph("<b>Основа (публикация / стандарт)</b>", st["p"])]]
               + [[Paragraph(_esc(m["name"]), st["p"]), Paragraph(_esc(m["ref"]), st["small"])] for m in methods],
               colWidths=[60 * mm, 114 * mm])
    mt.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F4F6"))]))
    el.append(mt)

    el.append(Paragraph("4. Метаданные", st["h"]))
    el.append(_kv([
        ("Устройство", s.get("device")), ("Программа", s.get("software")),
        ("Дата съёмки", s.get("date_taken")), ("Дата изменения", s.get("date_modified")),
        ("GPS", f"{s['latitude']}, {s['longitude']}" if s.get("latitude") is not None else None),
    ], st))

    prov = report.get("provenance") or {}
    el.append(Paragraph("5. Content Credentials (C2PA)", st["h"]))
    rows = [("Итог проверки", prov.get("verdict", "не проверялось"))]
    if prov.get("present"):
        rows += [("Статус валидатора", prov.get("state")), ("Подписант", prov.get("signer")),
                 ("Издатель сертификата", prov.get("issuer")), ("Время подписи", prov.get("signed_at")),
                 ("Приложение", prov.get("generator"))]
        if prov.get("ai_source"):
            rows.append(("Тип источника", prov["ai_source"]))
        acts = prov.get("actions") or []
        if acts:
            rows.append(("История действий", "; ".join(
                a["label"] + (f" ({a['agent']})" if a.get("agent") else "") for a in acts)))
        if prov.get("ingredients"):
            rows.append(("Ингредиенты", "; ".join(prov["ingredients"])))
        if prov.get("failures"):
            rows.append(("Ошибки проверки", "; ".join(prov["failures"])))
    el.append(_kv(rows, st))

    ai = report.get("ai") or {}
    el.append(Paragraph("6. Проверка на генерацию нейросетью", st["h"]))
    rows = [("Следы в метаданных", (", ".join(ai.get("signals") or []) or "не найдены"))]
    if ai.get("ml_probability") is not None:
        rows.append(("Ансамбль детекторов", f"{round(ai['ml_probability'] * 100)}% — {ai.get('ml_scale', '')}"))
        for k, v in (ai.get("ml_scores") or {}).items():
            rows.append((f"  {ai.get('ml_names', {}).get(k, k)}", f"{round(v * 100)}%"))
    else:
        rows.append(("Ансамбль детекторов", "не запускался"))
    el.append(_kv(rows, st))
    ev = report.get("evaluation")
    if ev:
        el.append(Paragraph(
            f"Точность детектора на нашем тестовом наборе ({ev['n']} изображений, вкл. GPT Image, Nano Banana, "
            f"Flux, SeeDream, SDXL): accuracy {ev['accuracy']:.0%}, precision {ev['precision']:.0%}, "
            f"recall {ev['recall']:.0%}, ROC-AUC {ev['roc_auc']:.2f}.", st["small"]))

    px = report.get("pixels") or {}
    el.append(Paragraph("7. Анализ пикселей", st["h"]))
    el.append(_kv([
        ("Качество JPEG (по таблицам)", px.get("jpeg_quality")),
        ("ELA: локальный выброс", f"{px.get('ela_score', 0)} σ, доля блоков {px.get('ela_hot_share', 0) * 100:.1f}%"
         if px.get("ela_applicable", True) else "не применимо (не JPEG)"),
        ("Copy-move (SIFT + RANSAC)", f"{px.get('copymove_inliers', 0)} согласованных пар из "
                                      f"{px.get('copymove_matches', 0)} — "
                                      + ("ОБНАРУЖЕНО клонирование" if px.get("copymove_found") else "не обнаружено")),
    ], st))
    pics = [(images.get("ela"), "ELA — тепловая карта ошибки сжатия"),
            (images.get("noise"), "Карта локального шума"),
            (images.get("copymove"), "Copy-move: красные линии — согласованные пары")]
    pics = [(p, c) for p, c in pics if p is not None]
    if pics:
        cells = [[_img(p, 55) for p, _ in pics], [Paragraph(c, st["small"]) for _, c in pics]]
        t = Table(cells, colWidths=[58 * mm] * len(pics))
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        el += [Spacer(1, 4), KeepTogether(t)]

    el.append(Paragraph("8. Выявленные признаки", st["h"]))
    for x in report["findings"]:
        mark = "▲" if x["level"] == "warning" else "•"
        col = "#E5484D" if x["level"] == "warning" else "#6B7280"
        el.append(Paragraph(f"<font color='{col}'>{mark}</font> {_esc(x['message'])}", st["p"]))

    el.append(Paragraph("9. Вывод", st["h"]))
    el.append(Paragraph(_esc(report["verdict"]), st["p"]))
    el.append(Spacer(1, 3))
    el.append(Paragraph(
        "Ограничения: отсутствие признаков не доказывает подлинность; метаданные можно подделать; "
        "детекторы ИИ вероятностные и ошибаются на новых генераторах и сильно сжатых файлах; "
        "ELA и карта шума — визуальные индикаторы и интерпретируются экспертом.", st["small"]))

    el.append(PageBreak())
    el.append(Paragraph("10. Журнал цепочки хранения (chain of custody)", st["h"]))
    log = report.get("custody") or []
    lt = Table([[Paragraph(f"<b>{c}</b>", st["p"]) for c in ("Время (UTC)", "Действие", "Кто", "SHA-256")]]
               + [[Paragraph(_esc(e["time"]), st["small"]), Paragraph(_esc(e["action"]), st["small"]),
                   Paragraph(_esc(e.get("actor")), st["small"]),
                   Paragraph(f"<font name='PF-M' size='6.5'>{_esc(e.get('sha256', ''))}</font>", st["small"])]
                  for e in log],
               colWidths=[32 * mm, 62 * mm, 26 * mm, 54 * mm])
    lt.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F4F6"))]))
    el.append(lt)
    el.append(Spacer(1, 18))
    sig = Table([[Paragraph("Эксперт: ____________________", st["p"]),
                  Paragraph(f"{_esc(case.get('examiner') or '')}", st["p"]),
                  Paragraph("Дата: ______________", st["p"])]], colWidths=[70 * mm, 60 * mm, 44 * mm])
    el.append(sig)
    el.append(Spacer(1, 10))
    el.append(Paragraph(
        "Заключение подготовлено с помощью PhotoForensics (учебный проект МУИТ, курс «Цифровая криминалистика»). "
        "Методы и пороги описаны в README репозитория github.com/hadesurl0/photoforensics.", st["small"]))
    doc.build(el, onFirstPage=on_page, onLaterPages=on_page)
    return buf.getvalue()
