"""PhotoForensics — веб-лаборатория криминалистики изображений (Streamlit)."""

from __future__ import annotations

import io
import json
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from forensics import FetchError, build_report, fetch_image, report_to_json, report_to_text
from forensics import detectors
from forensics.ai_detect import ml_available
from forensics.provenance import sdk_available
from forensics.report_pdf import build_pdf

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"
METRICS = ROOT / "eval_results" / "metrics.json"
REPO = "https://github.com/hadesurl0/photoforensics"
TYPES = ["jpg", "jpeg", "png", "tif", "tiff", "webp"]
EXAMPLES = [
    ("demo_c2pa_trusted.jpg", "Подпись C2PA", "доверенная подпись Adobe"),
    ("demo_c2pa_tampered.jpg", "Взлом C2PA", "пиксели изменены после подписи"),
    ("demo_copymove.jpg", "Copy-move", "клон фрагмента в кадре"),
    ("demo_fake.jpg", "Photoshop + GPS", "EXIF выдаёт редактор"),
    ("demo_ai_sd.png", "Stable Diffusion", "параметры генерации в PNG"),
    ("demo_ai_xmp.jpg", "Метка «ИИ»", "IPTC trainedAlgorithmicMedia"),
]

if not (SAMPLES / "demo_copymove.jpg").exists():
    try:
        import runpy
        runpy.run_path(str(ROOT / "scripts" / "make_samples.py"), run_name="__main__")
    except Exception:
        pass

st.set_page_config(page_title="PhotoForensics — лаборатория", page_icon="🔬", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea {font-family:'Inter',sans-serif;}
.block-container {padding-top:1.6rem; max-width:1240px;}
[data-testid="stHeader"] {background:transparent;}
.pf-bg {position:fixed; inset:0; z-index:-1; pointer-events:none;
  background:radial-gradient(900px 500px at 85% -10%, rgba(61,139,255,.16), transparent 60%),
             radial-gradient(700px 400px at -10% 10%, rgba(140,82,255,.10), transparent 60%);}
.pf-top {display:flex; align-items:center; justify-content:space-between; gap:1rem; margin-bottom:.4rem;}
.pf-logo {display:flex; align-items:center; gap:.7rem;}
.pf-mark {width:42px; height:42px; border-radius:12px; display:grid; place-items:center;
  background:linear-gradient(135deg,#3D8BFF,#8C52FF); box-shadow:0 8px 30px rgba(61,139,255,.35);}
.pf-name {font-weight:800; font-size:1.35rem; letter-spacing:-.02em;}
.pf-tag {font-size:.8rem; color:#8B95A7;}
.pf-chip {font-family:'JetBrains Mono',monospace; font-size:.72rem; color:#9FB4D8; border:1px solid #233044;
  background:#0F141C; padding:.28rem .6rem; border-radius:999px; white-space:nowrap;}
.pf-hero h1 {font-size:2.7rem; line-height:1.05; letter-spacing:-.035em; margin:.8rem 0 .4rem 0; font-weight:800;}
.pf-hero h1 span {background:linear-gradient(90deg,#3D8BFF,#B18CFF); -webkit-background-clip:text; color:transparent;}
.pf-hero p {color:#9AA4B5; font-size:1.05rem; max-width:760px; margin:0;}
.pf-methods {display:flex; flex-wrap:wrap; gap:.45rem; margin:1rem 0 1.4rem 0;}
.pf-m {font-size:.8rem; padding:.35rem .7rem; border-radius:10px; background:#11161E; border:1px solid #1E2733; color:#C9D2E0;}
.pf-m b {color:#6EA8FF; font-weight:600;}
.pf-card {background:#10141B; border:1px solid #1E2631; border-radius:18px; padding:1.1rem 1.2rem;}
.pf-verdict {border-radius:20px; padding:1.3rem 1.4rem; display:flex; gap:1.3rem; align-items:center;
  border:1px solid; margin-bottom:1rem;}
.pf-verdict.red {background:linear-gradient(135deg,rgba(229,72,77,.18),rgba(229,72,77,.05)); border-color:rgba(229,72,77,.45);}
.pf-verdict.orange {background:linear-gradient(135deg,rgba(245,158,11,.18),rgba(245,158,11,.05)); border-color:rgba(245,158,11,.45);}
.pf-verdict.green {background:linear-gradient(135deg,rgba(34,160,107,.20),rgba(34,160,107,.05)); border-color:rgba(34,160,107,.45);}
.pf-verdict .lbl {font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:#9AA4B5;}
.pf-verdict .ttl {font-size:1.35rem; font-weight:750; line-height:1.25; margin-top:.2rem;}
.pf-verdict .sub {color:#B6C0CF; font-size:.92rem; margin-top:.35rem;}
.pf-sig {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.7rem; margin-bottom:1rem;}
@media (max-width:900px){.pf-sig{grid-template-columns:repeat(2,minmax(0,1fr));} .pf-hero h1{font-size:2rem;}}
.pf-s {background:#10141B; border:1px solid #1E2631; border-radius:16px; padding:.85rem .95rem; position:relative; overflow:hidden;}
.pf-s:before {content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:#3A4352;}
.pf-s.ok:before {background:#22A06B;} .pf-s.warn:before {background:#F59E0B;} .pf-s.bad:before {background:#E5484D;}
.pf-s .k {font-size:.72rem; letter-spacing:.1em; text-transform:uppercase; color:#8B95A7;}
.pf-s .v {font-size:1.02rem; font-weight:650; margin-top:.25rem;}
.pf-s .d {font-size:.8rem; color:#8B95A7; margin-top:.2rem;}
.pf-grid {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.6rem;}
.pf-fact {background:#0E1218; border:1px solid #1C2430; border-radius:12px; padding:.6rem .8rem;}
.pf-fact .k {font-size:.7rem; color:#7D879A; text-transform:uppercase; letter-spacing:.08em;}
.pf-fact .v {font-size:.98rem; font-weight:600; margin-top:.15rem; word-break:break-word;}
.pf-fact.warn {border-color:rgba(245,158,11,.5);} .pf-fact.bad {border-color:rgba(229,72,77,.55);}
.pf-find {border-radius:12px; padding:.7rem .9rem; margin-bottom:.5rem; background:#0E1218; border:1px solid #1C2430;
  display:flex; gap:.7rem; align-items:flex-start;}
.pf-find .dot {width:10px; height:10px; border-radius:50%; margin-top:.38rem; flex:0 0 10px;}
.pf-find.warning .dot {background:#F59E0B; box-shadow:0 0 12px rgba(245,158,11,.8);}
.pf-find.info .dot {background:#3D8BFF;}
.pf-bar {height:10px; border-radius:99px; background:#1A212C; overflow:hidden;}
.pf-bar > div {height:100%; border-radius:99px;}
.pf-model {margin-bottom:.9rem;}
.pf-model .row {display:flex; justify-content:space-between; font-size:.9rem; margin-bottom:.3rem;}
.pf-model .row span:last-child {font-family:'JetBrains Mono',monospace;}
.pf-model .ref {font-size:.75rem; color:#7D879A; margin-top:.25rem;}
.pf-mono {font-family:'JetBrains Mono',monospace; font-size:.8rem; word-break:break-all; color:#C9D2E0;}
.pf-tl {border-left:2px solid #263042; margin-left:.4rem; padding-left:1rem;}
.pf-tl .it {position:relative; margin-bottom:.8rem;}
.pf-tl .it:before {content:""; position:absolute; left:-1.42rem; top:.35rem; width:10px; height:10px; border-radius:50%;
  background:#3D8BFF; box-shadow:0 0 0 3px #0A0C10;}
.pf-tl .t {font-size:.75rem; color:#7D879A; font-family:'JetBrains Mono',monospace;}
.pf-muted {color:#8B95A7; font-size:.86rem;}
.pf-foot {color:#5F6A7D; font-size:.8rem; text-align:center; margin:2.5rem 0 1rem 0;}
div[data-testid="stTabs"] button p {font-size:.92rem; font-weight:600;}
</style>
<div class="pf-bg"></div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def h(x) -> str:
    return escape("—" if x in (None, "") else str(x))


def fmt_date(value):
    if not value:
        return "—"
    try:
        return datetime.strptime(value, "%Y:%m:%d %H:%M:%S").strftime("%d.%m.%Y %H:%M")
    except ValueError:
        return value


def fact(key, value, level=""):
    return f'<div class="pf-fact {level}"><div class="k">{h(key)}</div><div class="v">{h(value)}</div></div>'


def gauge(score: int, color: str) -> str:
    r, c = 46, 2 * 3.14159 * 46
    off = c * (1 - score / 100)
    return f"""<svg width="120" height="120" viewBox="0 0 120 120" style="flex:0 0 120px">
      <circle cx="60" cy="60" r="{r}" stroke="#1E2631" stroke-width="10" fill="none"/>
      <circle cx="60" cy="60" r="{r}" stroke="{color}" stroke-width="10" fill="none" stroke-linecap="round"
        stroke-dasharray="{c:.1f}" stroke-dashoffset="{off:.1f}" transform="rotate(-90 60 60)"
        style="filter:drop-shadow(0 0 8px {color}88)"/>
      <text x="60" y="58" text-anchor="middle" fill="#E8ECF2" font-size="28" font-weight="800" font-family="Inter">{score}</text>
      <text x="60" y="78" text-anchor="middle" fill="#8B95A7" font-size="10" font-family="Inter" letter-spacing="2">РИСК</text>
    </svg>"""


def bar(p: float) -> str:
    pct = round(p * 100)
    col = "#E5484D" if p >= .7 else "#F59E0B" if p >= .3 else "#22A06B"
    return f'<div class="pf-bar"><div style="width:{max(pct, 2)}%; background:{col}"></div></div>'


def risk(report) -> int:
    codes = {f["code"] for f in report["findings"]}
    p = (report.get("ai") or {}).get("ml_probability")
    r = 12
    if p is not None:
        r = max(r, round(p * 100))
    if codes & {"AI_METADATA", "C2PA_AI"}:
        r = max(r, 92)
    if codes & {"COPY_MOVE", "C2PA_INVALID", "ELA_HOTSPOT"}:
        r = max(r, 85)
    if any(f["level"] == "warning" for f in report["findings"]):
        r = max(r, 45)
    if "C2PA_TRUSTED" in codes and not any(f["level"] == "warning" for f in report["findings"]) \
            and not (p and p > .3):
        r = 6
    return int(min(r, 99))


def set_photo(data, name, source):
    st.session_state.update(photo=data, name=name, source=source)


def reset():
    for k in ("photo", "name", "source"):
        st.session_state.pop(k, None)
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1


@st.cache_data(show_spinner=False, max_entries=24)
def analyze(data: bytes, name: str, source, use_ml: bool, models: tuple, pixels: bool):
    return build_report(data, name, use_ml=use_ml, models=models or None, source=source, pixels=pixels)


@st.cache_data(show_spinner=False)
def eval_metrics():
    if METRICS.exists():
        return json.loads(METRICS.read_text())
    return None


@st.cache_data(show_spinner=False)
def thumb(path: str) -> Image.Image:
    return ImageOps.fit(Image.open(path).convert("RGB"), (480, 300))


def open_image(data: bytes) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


# ---------------------------------------------------------------- sidebar: дело
with st.sidebar:
    st.markdown("### 🗂️ Карточка дела")
    case_id = st.text_input("Номер дела", value=st.session_state.get("case_id")
                            or datetime.now().strftime("PF-%Y%m%d-%H%M"), key="case_id")
    examiner = st.text_input("Эксперт", placeholder="Фамилия И.О.", key="examiner")
    org = st.text_input("Организация", value="МУИТ, кафедра кибербезопасности", key="org")
    question = st.text_area("Вопрос эксперту", height=80, key="question",
                            value="Является ли изображение подлинной фотографией? Подвергалось ли оно "
                                  "монтажу или генерации ИИ?")
    st.markdown("### ⚙️ Методы")
    use_ml = st.toggle("Нейросети-детекторы ИИ", value=ml_available(), disabled=not ml_available(),
                       help="Ансамбль моделей из статей CVPR 2025")
    pick = st.multiselect("Модели ансамбля", options=list(detectors.INFO),
                          default=[k for k in detectors.DEFAULT_ENSEMBLE if k in detectors.INFO],
                          format_func=lambda k: f"{detectors.INFO[k].name} ({detectors.INFO[k].venue})",
                          disabled=not use_ml)
    use_px = st.toggle("Анализ пикселей (ELA, шум, copy-move)", value=True)
    if not ml_available():
        st.caption("Нейросети выключены: установите `pip install -r requirements-ml.txt`.")
    if not sdk_available():
        st.caption("Проверка подписи C2PA недоступна: нужен Python 3.10+ и `pip install c2pa-python`.")
    st.markdown(f"[Исходный код на GitHub]({REPO})")

# ---------------------------------------------------------------- hero
st.markdown(f"""
<div class="pf-top">
  <div class="pf-logo">
    <div class="pf-mark"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2"
      stroke-linecap="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5 21 21"/><path d="M8 10.5h5M10.5 8v5"/></svg></div>
    <div><div class="pf-name">PhotoForensics</div><div class="pf-tag">Лаборатория криминалистики изображений</div></div>
  </div>
  <div class="pf-chip">дело {h(case_id)}</div>
</div>
""", unsafe_allow_html=True)

if "photo" not in st.session_state:
    st.markdown("""
    <div class="pf-hero"><h1>Настоящее фото, монтаж<br>или <span>нейросеть?</span></h1>
    <p>Пять независимых проверок, как в научной криминалистике: метаданные, криптоподпись C2PA, анализ пикселей
    и ансамбль детекторов ИИ из статей CVPR 2025. На выходе — заключение эксперта в PDF.</p></div>
    <div class="pf-methods">
      <div class="pf-m"><b>EXIF/XMP</b> метаданные и GPS</div>
      <div class="pf-m"><b>C2PA</b> проверка подписи</div>
      <div class="pf-m"><b>ELA</b> Krawetz 2007</div>
      <div class="pf-m"><b>Copy-move</b> SIFT · Amerini 2011</div>
      <div class="pf-m"><b>Шум</b> Lyu 2014</div>
      <div class="pf-m"><b>ИИ</b> Community Forensics + B-Free</div>
      <div class="pf-m"><b>PDF</b> ISO/IEC 27037</div>
    </div>""", unsafe_allow_html=True)

    t_file, t_url, t_cam, t_demo = st.tabs(["📁  Файл", "🔗  Ссылка", "📷  Камера", "🧪  Примеры"])
    with t_file:
        up = st.file_uploader("Перетащите фото сюда", type=TYPES,
                              key=f"up_{st.session_state.get('uploader_key', 0)}")
        if up is not None:
            set_photo(up.getvalue(), up.name, None)
            st.rerun()
    with t_url:
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
        url = c1.text_input("Ссылка на фото или страницу", placeholder="https://…")
        if c2.button("Скачать", width="stretch", type="primary") and url:
            try:
                data, name, final = fetch_image(url)
                set_photo(data, name, final)
                st.rerun()
            except FetchError as e:
                st.error(str(e))
        st.caption("Принимаем прямую ссылку на картинку или страницу с превью (og:image). "
                   "Внутренние адреса сети заблокированы.")
    with t_cam:
        shot = st.camera_input("Сделать снимок", key=f"cam_{st.session_state.get('uploader_key', 0)}")
        if shot is not None:
            set_photo(shot.getvalue(), "camera.jpg", "камера устройства")
            st.rerun()
    with t_demo:
        cols = st.columns(3)
        for i, (fn, title, desc) in enumerate(EXAMPLES):
            p = SAMPLES / fn
            with cols[i % 3].container(border=True):
                if p.exists():
                    st.image(thumb(str(p)), width="stretch")
                st.markdown(f"**{title}**  \n<span class='pf-muted'>{desc}</span>", unsafe_allow_html=True)
                if st.button("Исследовать", key=f"ex_{fn}", width="stretch", disabled=not p.exists()):
                    set_photo(p.read_bytes(), fn, "пример из набора")
                    st.rerun()

    m = eval_metrics()
    if m and "original" in m:
        key = "+".join(k for k in ("commfor", "bfree", "swinv2") if k in detectors.DEFAULT_ENSEMBLE)
        best = m["original"].get(key) or next(iter(m["original"].values()))
        st.markdown(f"""<div class="pf-card" style="margin-top:1rem">
        <div class="pf-muted">Проверено на тесте из {best['n']} изображений (GPT Image 1.5, Nano Banana Pro, Flux,
        SeeDream 4.5, SDXL + реальные фото)</div>
        <div style="display:flex; gap:2rem; flex-wrap:wrap; margin-top:.5rem">
          <div><div class="pf-muted">Accuracy</div><div style="font-size:1.6rem;font-weight:800">{best['accuracy']:.0%}</div></div>
          <div><div class="pf-muted">Precision</div><div style="font-size:1.6rem;font-weight:800">{best['precision']:.0%}</div></div>
          <div><div class="pf-muted">Recall</div><div style="font-size:1.6rem;font-weight:800">{best['recall']:.0%}</div></div>
          <div><div class="pf-muted">ROC-AUC</div><div style="font-size:1.6rem;font-weight:800">{best['roc_auc']:.2f}</div></div>
        </div></div>""", unsafe_allow_html=True)
    st.markdown('<div class="pf-foot">МУИТ · Цифровая криминалистика · Мирланов А., Жумаханова К., Мурат Р.</div>',
                unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------------------- анализ
data, name, source = st.session_state["photo"], st.session_state["name"], st.session_state.get("source")
with st.status("Исследуем объект…", expanded=False) as status:
    st.write("① хэши SHA-256 / SHA-1 / MD5 → ② метаданные → ③ подпись C2PA → ④ пиксели → ⑤ нейросети")
    try:
        report = analyze(data, name, source, bool(use_ml and pick), tuple(pick), use_px)
    except Exception as e:  # битый файл и т.п.
        status.update(label="Не удалось открыть файл", state="error")
        st.error(f"Файл не распознан как изображение: {e}")
        st.button("↩ Другой файл", on_click=reset)
        st.stop()
    status.update(label="Исследование завершено", state="complete")

case = {"case_id": case_id, "examiner": examiner, "organization": org, "question": question}
report = {**report, "case": case}
imgs = report.get("_images") or {}
ai = report.get("ai") or {}
prov = report.get("provenance") or {}
px = report.get("pixels")
codes = {f["code"] for f in report["findings"]}
level = report["verdict_level"]
score = risk(report)
color = {"red": "#E5484D", "orange": "#F59E0B", "green": "#22A06B"}[level]
warns = sum(f["level"] == "warning" for f in report["findings"])

c1, c2 = st.columns([5, 1], vertical_alignment="center")
with c1:
    st.markdown(f"""<div class="pf-verdict {level}">{gauge(score, color)}
      <div><div class="lbl">Вывод эксперта</div><div class="ttl">{h(report['verdict'])}</div>
      <div class="sub">{h(name)} · {warns} тревожн. признак(ов) из {len(report['findings'])} · SHA-256
      <span class="pf-mono">{report['hashes']['sha256'][:16]}…</span></div></div></div>""", unsafe_allow_html=True)
with c2:
    st.button("↩ Новое\nисследование", on_click=reset, width="stretch")


def sig_card(k, v, d, cls):
    return f'<div class="pf-s {cls}"><div class="k">{k}</div><div class="v">{h(v)}</div><div class="d">{h(d)}</div></div>'


meta_bad = codes & {"EDITED", "MODIFIED_AFTER_CAPTURE", "NO_METADATA", "AI_METADATA"}
s_meta = sig_card("Метаданные", "Подозрительно" if meta_bad else "Чисто",
                  report["summary"].get("device") or report["file"]["format"], "warn" if meta_bad else "ok")
if not prov or not prov.get("available"):
    s_c2 = sig_card("C2PA", "Не проверялось", "нужен c2pa-python", "")
elif not prov.get("present"):
    s_c2 = sig_card("C2PA", "Нет подписи", "Content Credentials нет", "")
elif prov.get("state") == "Trusted":
    s_c2 = sig_card("C2PA", "Подпись верна", prov.get("signer"), "bad" if prov.get("ai_source") else "ok")
elif prov.get("state") == "Valid":
    s_c2 = sig_card("C2PA", "Не доверенная", prov.get("signer"), "warn")
else:
    s_c2 = sig_card("C2PA", "Подделка / изменено", "подпись не сходится", "bad")
if px is None:
    s_px = sig_card("Пиксели", "Не проверялось", "включите в настройках", "")
else:
    bad = px["copymove_found"] or px["ela_suspicious"]
    s_px = sig_card("Пиксели", "Следы монтажа" if bad else "Без аномалий",
                    "copy-move найден" if px["copymove_found"] else f"JPEG Q≈{px.get('jpeg_quality') or '—'}",
                    "bad" if bad else "ok")
p = ai.get("ml_probability")
if p is None:
    s_ai = sig_card("Нейросети", "Не запускались", "ансамбль выключен", "")
else:
    s_ai = sig_card("Нейросети", f"ИИ: {round(p * 100)}%", ai.get("ml_scale"),
                    "bad" if p >= .7 else "warn" if p >= .3 else "ok")
st.markdown(f'<div class="pf-sig">{s_meta}{s_c2}{s_px}{s_ai}</div>', unsafe_allow_html=True)

tabs = st.tabs(["Обзор", "Нейросети", "C2PA", "Пиксели", "Карта", "Метаданные", "Хэши и хранение", "Заключение"])

with tabs[0]:
    a, b = st.columns([1, 1.15], gap="large")
    with a:
        st.image(open_image(data), width="stretch")
    with b:
        s = report["summary"]
        f = report["file"]
        st.markdown('<div class="pf-grid">' + "".join([
            fact("Устройство", s.get("device"), "" if s.get("device") else "warn"),
            fact("Программа", s.get("software"), "bad" if "EDITED" in codes else ""),
            fact("Дата съёмки", fmt_date(s.get("date_taken"))),
            fact("Изменено", fmt_date(s.get("date_modified")), "warn" if "MODIFIED_AFTER_CAPTURE" in codes else ""),
            fact("Формат", f"{f['format']} · {f['resolution']}"),
            fact("Размер", f"{f['size_bytes'] / 1024:.0f} КБ"),
            fact("GPS", f"{s['latitude']:.5f}, {s['longitude']:.5f}" if s.get("latitude") is not None else None,
                 "warn" if s.get("latitude") is not None else ""),
            fact("Источник", source or "загрузка"),
        ]) + "</div>", unsafe_allow_html=True)
        st.markdown("#### Признаки")
        for x in sorted(report["findings"], key=lambda x: x["level"] != "warning"):
            st.markdown(f'<div class="pf-find {x["level"]}"><div class="dot"></div><div>{h(x["message"])}</div></div>',
                        unsafe_allow_html=True)

with tabs[1]:
    if p is None:
        st.info("Нейросетевая проверка выключена — включите её в боковой панели (≫ слева сверху).")
    else:
        a, b = st.columns([1, 1], gap="large")
        with a:
            st.markdown(f"#### Ансамбль: {round(p * 100)}%")
            st.markdown(bar(p), unsafe_allow_html=True)
            st.markdown(f"<p class='pf-muted' style='margin-top:.5rem'>{h(ai.get('ml_scale'))}. Логиты моделей "
                        "усредняются (late fusion), шкала вывода — по образцу ENFSI.</p>", unsafe_allow_html=True)
            for k, v in (ai.get("ml_scores") or {}).items():
                inf = detectors.INFO[k]
                st.markdown(f"""<div class="pf-model"><div class="row"><span><b>{h(inf.name)}</b> ·
                {h(inf.venue)}</span><span>{round(v * 100)}%</span></div>{bar(v)}
                <div class="ref">{h(inf.arch)} · лицензия {h(inf.license)} · <a href="{inf.url}">статья</a></div></div>""",
                            unsafe_allow_html=True)
            if ai.get("ml_error"):
                st.warning(ai["ml_error"])
            if ai.get("small_image"):
                st.caption("Картинка меньше 256 px — оценка ненадёжна.")
        with b:
            m = eval_metrics()
            if m:
                st.markdown("#### Точность на нашем тесте")
                rows = []
                for cond, label in (("original", "оригинал"), ("jpeg75", "JPEG Q75")):
                    for model, r in (m.get(cond) or {}).items():
                        rows.append({"Условие": label,
                                     "Модель": " + ".join(detectors.INFO[k].name for k in model.split("+")),
                                     "Accuracy": r["accuracy"],
                                     "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1"],
                                     "ROC-AUC": r["roc_auc"]})
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                             column_config={c: st.column_config.NumberColumn(format="%.2f")
                                            for c in ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC")})
                st.caption("Набор: 58 ИИ (GPT Image 1.5, Nano Banana Pro, SeeDream 4.5, Flux, SDXL) + 82 реальных. "
                           "Порог 0.5. JPEG Q75 — проверка устойчивости, как в AIGIBench.")
        if ai.get("signals"):
            st.markdown("#### Следы в метаданных")
            for sgn in ai["signals"]:
                st.markdown(f'<div class="pf-find warning"><div class="dot"></div><div>{h(sgn)}</div></div>',
                            unsafe_allow_html=True)

with tabs[2]:
    if not prov or not prov.get("available"):
        st.info("SDK C2PA не установлен. На Python 3.10+: `pip install c2pa-python`.")
    elif not prov.get("present"):
        st.markdown("#### Content Credentials не найдены")
        st.markdown("<p class='pf-muted'>Подписи нет — так у большинства фото из мессенджеров и соцсетей. "
                    "ChatGPT, Adobe Firefly, Leica, Sony и Google Pixel подписывают файлы — если её стёрли, "
                    "это тоже говорит о пересохранении.</p>", unsafe_allow_html=True)
    else:
        a, b = st.columns([1, 1], gap="large")
        with a:
            st.markdown(f"#### {h(prov.get('verdict'))}")
            st.markdown('<div class="pf-grid">' + "".join([
                fact("Статус", prov.get("state"), "bad" if prov.get("state") == "Invalid" else
                     "warn" if prov.get("state") == "Valid" else ""),
                fact("Подписант", prov.get("signer")),
                fact("Издатель сертификата", prov.get("issuer")),
                fact("Время подписи", (prov.get("signed_at") or "")[:19].replace("T", " ")),
                fact("Приложение", prov.get("generator")),
                fact("Алгоритм", prov.get("alg")),
            ]) + "</div>", unsafe_allow_html=True)
            if prov.get("ai_source"):
                st.error(f"Манифест указывает: {prov['ai_source']}")
            for fl in prov.get("failures") or []:
                st.markdown(f'<div class="pf-find warning"><div class="dot"></div><div>{h(fl)}</div></div>',
                            unsafe_allow_html=True)
        with b:
            st.markdown("#### История правок")
            items = "".join(f'<div class="it"><div class="t">{h(a_.get("when") or "")}</div>'
                            f'<b>{h(a_["label"])}</b>{" · " + h(a_["agent"]) if a_.get("agent") else ""}</div>'
                            for a_ in prov.get("actions") or [])
            ings = "".join(f'<div class="it"><div class="t">ингредиент</div>{h(i)}</div>'
                           for i in prov.get("ingredients") or [])
            st.markdown(f'<div class="pf-tl">{items + ings or "<span class=pf-muted>действий не записано</span>"}</div>',
                        unsafe_allow_html=True)
            st.caption("Проверка через официальный SDK c2pa-rs: подпись COSE, цепочка сертификатов до C2PA Trust List, "
                       "хэш-привязка к пикселям.")

with tabs[3]:
    if px is None:
        st.info("Анализ пикселей выключен в боковой панели.")
    else:
        v = st.segmented_control("Слой", ["ELA", "ELA поверх фото", "Шум", "Copy-move"], default="ELA",
                                 key="layer")
        a, b = st.columns([1.4, 1], gap="large")
        with a:
            pic = {"ELA": imgs.get("ela"), "ELA поверх фото": imgs.get("ela_overlay"),
                   "Шум": imgs.get("noise"), "Copy-move": imgs.get("copymove")}.get(v or "ELA")
            if pic is not None:
                st.image(pic, width="stretch")
            else:
                st.markdown("<p class='pf-muted'>Ключевых точек для сопоставления не найдено.</p>",
                            unsafe_allow_html=True)
        with b:
            if v in ("ELA", "ELA поверх фото", None):
                st.markdown("#### Error Level Analysis")
                st.markdown("<p class='pf-muted'>Фото пересохраняется в JPEG Q95 и сравнивается с оригиналом. "
                            "Вставка, сжатая иначе, светится сильнее соседей с такой же текстурой. "
                            "Края и мелкие детали светятся всегда — это норма.</p>", unsafe_allow_html=True)
                st.metric("Локальный выброс", f"{px['ela_score']} σ",
                          "подозрительно" if px["ela_suspicious"] else "в пределах нормы",
                          delta_color="inverse" if px["ela_suspicious"] else "off")
            elif v == "Шум":
                st.markdown("#### Карта шума")
                st.markdown("<p class='pf-muted'>σ шума в блоках 32×32 по вейвлет-подполосе HH. "
                            "Фрагмент с другой камеры или после размытия выделяется пятном другого цвета. "
                            "Только для визуальной оценки эксперта.</p>", unsafe_allow_html=True)
            else:
                st.markdown("#### Copy-move")
                st.markdown("<p class='pf-muted'>SIFT-точки сопоставляются внутри кадра (тест g2NN), затем RANSAC "
                            "ищет одно общее смещение. Красные линии — пары, подтверждённые геометрией.</p>",
                            unsafe_allow_html=True)
                st.metric("Согласованных пар", px["copymove_inliers"], f"из {px['copymove_matches']} совпадений",
                          delta_color="off")
                if px["copymove_found"]:
                    st.error("Обнаружено клонирование фрагмента.")
            for n in px.get("notes") or []:
                st.caption(n)

with tabs[4]:
    s = report["summary"]
    if s.get("latitude") is not None:
        st.map(pd.DataFrame({"lat": [s["latitude"]], "lon": [s["longitude"]]}), zoom=13)
        st.markdown(f"[Открыть в Google Maps](https://maps.google.com/?q={s['latitude']},{s['longitude']}) · "
                    f"[2ГИС](https://2gis.kz/geo/{s['longitude']},{s['latitude']})")
    else:
        st.info("GPS-координат в файле нет.")

with tabs[5]:
    rows = [{"Группа": g, "Тег": k, "Значение": str(v)[:300]}
            for g, d in (("EXIF", report["exif"]), ("GPS", report["gps"]), ("Блоки файла", report["text"]))
            for k, v in d.items()]
    if rows:
        q = st.text_input("Поиск по тегам", placeholder="Make, Software, DateTime…")
        df = pd.DataFrame(rows)
        if q:
            df = df[df.apply(lambda r: q.lower() in (r["Тег"] + r["Значение"]).lower(), axis=1)]
        st.dataframe(df, hide_index=True, width="stretch", height=420)
    else:
        st.info("Метаданных нет.")

with tabs[6]:
    hs = report["hashes"]
    st.markdown('<div class="pf-card">' + "".join(
        f"<div style='margin-bottom:.6rem'><div class='pf-muted'>{k.upper()}</div><div class='pf-mono'>{v}</div></div>"
        for k, v in hs.items()) + "</div>", unsafe_allow_html=True)
    st.markdown("#### Цепочка хранения (ISO/IEC 27037)")
    st.markdown('<div class="pf-tl">' + "".join(
        f'<div class="it"><div class="t">{h(e["time"])} · {h(e.get("actor"))}</div>{h(e["action"])}</div>'
        for e in report.get("custody") or []) + "</div>", unsafe_allow_html=True)
    st.caption("Файл анализируется только в памяти и не изменяется; хэш повторно сверяется перед выдачей заключения.")

with tabs[7]:
    imgs_pdf = {**imgs, "original": open_image(data)}
    a, b, c = st.columns(3)
    with a:
        try:
            pdf = build_pdf(report, imgs_pdf, case)
            st.download_button("📄 PDF-заключение", pdf, file_name=f"zakluchenie_{case_id}.pdf",
                               mime="application/pdf", width="stretch", type="primary")
        except Exception as e:
            st.error(f"PDF не собрался: {e}")
    b.download_button("JSON для экспертизы", report_to_json(report), file_name=f"{case_id}.json",
                      mime="application/json", width="stretch")
    c.download_button("TXT-отчёт", report_to_text(report), file_name=f"{case_id}.txt", width="stretch")
    if not examiner:
        st.caption("Заполните «Эксперт» в карточке дела (боковая панель) — ФИО попадёт в заключение.")
    with st.expander("Предпросмотр текста"):
        st.code(report_to_text(report), language=None)

st.markdown(f'<div class="pf-foot">PhotoForensics {report.get("version", "")} · МУИТ · '
            f'<a href="{REPO}" style="color:#6EA8FF">GitHub</a></div>', unsafe_allow_html=True)
