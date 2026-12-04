"""Веб-интерфейс PhotoForensics (Streamlit)."""

from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from forensics import FetchError, build_report, fetch_image, report_to_json, report_to_text
from forensics.ai_detect import DEFAULT_MODEL, ml_available

TYPES = ["jpg", "jpeg", "png", "tiff", "tif", "webp"]
SAMPLES = Path(__file__).resolve().parent / "samples"
REPO = "https://github.com/hadesurl0/photoforensics"
EXAMPLES = [
    ("demo_fake.jpg", "📱 Подделка", "iPhone + Photoshop + GPS"),
    ("demo_ai_sd.png", "🤖 ИИ-картинка", "следы Stable Diffusion"),
    ("demo_ai_xmp.jpg", "🏷️ Метка «ИИ»", "Adobe Firefly, IPTC"),
    ("demo_clean.jpg", "🧼 Без данных", "как после мессенджера"),
]

st.set_page_config(page_title="PhotoForensics", page_icon="🕵️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.pf-hero h1 {font-size: 2.4rem; margin: 0; padding: 0;}
.pf-hero p {color: #5b6270; margin: .2rem 0 0 0; font-size: 1.05rem;}
.pf-steps {display:flex; gap:.5rem; margin:.8rem 0 1.2rem 0; flex-wrap:wrap;}
.pf-step {background:#fff; border:1px solid #e4e7ec; border-radius:999px; padding:.25rem .8rem; font-size:.85rem; color:#344054;}
.pf-step b {color:#007AFF;}
.pf-verdict {border-radius:16px; padding:1.1rem 1.3rem; margin:.2rem 0 1rem 0; display:flex; gap:1rem; align-items:center;}
.pf-verdict .ico {font-size:2.2rem; line-height:1;}
.pf-verdict .ttl {font-size:1.25rem; font-weight:700; margin:0;}
.pf-verdict .sub {margin:.15rem 0 0 0; opacity:.85; font-size:.95rem;}
.pf-red {background:#FDECEC; color:#8A1C1C; border:1px solid #F5C2C2;}
.pf-orange {background:#FFF4E5; color:#7A4100; border:1px solid #FBD9A8;}
.pf-green {background:#E9F7EF; color:#14532D; border:1px solid #B7E4C7;}
.pf-grid {display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:.7rem;}
.pf-fact {background:#fff; border:1px solid #e4e7ec; border-radius:12px; padding:.7rem .9rem;}
.pf-fact .k {font-size:.78rem; color:#667085; text-transform:uppercase; letter-spacing:.04em;}
.pf-fact .v {font-size:1.05rem; font-weight:600; color:#101828; margin-top:.15rem; word-break:break-word;}
.pf-fact.warn {border-color:#FBD9A8; background:#FFFBF5;}
.pf-fact.bad {border-color:#F5C2C2; background:#FFF8F8;}
.pf-find {border-radius:10px; padding:.65rem .9rem; margin-bottom:.5rem; border:1px solid #e4e7ec; background:#fff;}
.pf-find.warning {border-left:5px solid #F59E0B;}
.pf-find.info {border-left:5px solid #007AFF;}
.pf-muted {color:#667085; font-size:.88rem;}
</style>
""", unsafe_allow_html=True)


def fmt_date(value):
    if not value:
        return "—"
    try:
        return datetime.strptime(value, "%Y:%m:%d %H:%M:%S").strftime("%d.%m.%Y %H:%M")
    except ValueError:
        return value


def fact(key, value, level=""):
    return (f'<div class="pf-fact {level}"><div class="k">{escape(key)}</div>'
            f'<div class="v">{escape(str(value))}</div></div>')


def set_photo(data, name, source):
    st.session_state["photo"] = (data, name, source)


def reset():
    st.session_state.pop("photo", None)
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1


@st.cache_data(show_spinner=False, max_entries=20)
def analyze(data: bytes, name: str, source, use_ml: bool):
    return build_report(data, name, use_ml=use_ml, source=source)


with st.sidebar:
    st.markdown("### ⚙️ Настройки")
    has_ml = ml_available()
    use_ml = st.toggle("🤖 Нейросеть-детектор ИИ", value=has_ml, disabled=not has_ml)
    if has_ml:
        st.caption(f"Модель `{DEFAULT_MODEL}`. Первая проверка скачивает её (~800 МБ).")
    else:
        st.caption("Выключено. Установить: `pip install -r requirements-ml.txt`")
    st.divider()
    st.markdown("### 🧭 Что проверяем")
    st.markdown(
        "- **EXIF**: устройство, даты, программа\n"
        "- **GPS**: место съёмки\n"
        "- **Хэш**: отпечаток улики\n"
        "- **ИИ**: следы генератора и нейросеть"
    )
    st.divider()
    st.caption(f"[GitHub]({REPO}) · MIT")

st.markdown(
    '<div class="pf-hero"><h1>🕵️ PhotoForensics</h1>'
    '<p>Криминалистический анализ фото: метаданные, GPS, цифровой отпечаток и проверка на ИИ-генерацию</p></div>'
    '<div class="pf-steps"><span class="pf-step"><b>1</b> Загрузите фото</span>'
    '<span class="pf-step"><b>2</b> Получите выводы</span>'
    '<span class="pf-step"><b>3</b> Скачайте отчёт</span></div>',
    unsafe_allow_html=True,
)

if "photo" not in st.session_state:
    tab_file, tab_url, tab_cam, tab_demo = st.tabs(["📁 Файл", "🔗 Ссылка с сайта", "📷 Камера", "🧪 Примеры"])

    with tab_file:
        up = st.file_uploader("Перетащите фото или выберите файл", type=TYPES,
                              key=f"up_{st.session_state.get('uploader_key', 0)}")
        if up is not None:
            set_photo(up.getvalue(), up.name, None)
            st.rerun()
        st.caption("Лучше загружать **оригинал** с телефона: мессенджеры и соцсети стирают метаданные.")

    with tab_url:
        with st.form("url_form"):
            url = st.text_input("Ссылка на фото или на страницу (объявление, пост, статья)",
                                placeholder="https://…")
            go = st.form_submit_button("Скачать и проверить", type="primary")
        if go and url:
            with st.spinner("Скачиваем изображение…"):
                try:
                    set_photo(*fetch_image(url))
                except FetchError as e:
                    st.error(str(e))
            if "photo" in st.session_state:
                st.rerun()
        st.caption("Со страницы берём её главное изображение (og:image). Локальные адреса заблокированы.")

    with tab_cam:
        shot = st.camera_input("Сделать снимок", key=f"cam_{st.session_state.get('uploader_key', 0)}")
        if shot is not None:
            set_photo(shot.getvalue(), "camera.jpg", "камера браузера")
            st.rerun()

    with tab_demo:
        if not (SAMPLES / "demo_fake.jpg").exists():
            st.info("Сначала создайте примеры: `python scripts/make_samples.py`")
        else:
            cols = st.columns(len(EXAMPLES))
            for col, (fname, title, desc) in zip(cols, EXAMPLES):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{title}**")
                        st.caption(desc)
                        if st.button("Проверить", key=f"ex_{fname}", use_container_width=True):
                            set_photo((SAMPLES / fname).read_bytes(), fname, None)
                            st.rerun()
    st.stop()

data, name, source = st.session_state["photo"]

try:
    with st.spinner("Анализируем…" + (" Нейросеть думает несколько секунд." if use_ml else "")):
        report = analyze(data, name, source, use_ml)
except Exception as e:
    st.error(f"Не удалось прочитать файл как изображение: {e}")
    st.button("↩️ Загрузить другое фото", on_click=reset, type="primary")
    st.stop()

f, s, ai, h = report["file"], report["summary"], report["ai"], report["hashes"]
findings = report["findings"]
codes = {x["code"] for x in findings}
warns = [x for x in findings if x["level"] == "warning"]

if codes & {"AI_METADATA", "AI_MODEL_HIGH"}:
    cls, ico = "pf-red", "🤖"
elif warns:
    cls, ico = "pf-orange", "⚠️"
else:
    cls, ico = "pf-green", "✅"

top_l, top_r = st.columns([4, 1], vertical_alignment="center")
with top_l:
    sub = f"Предупреждений: {len(warns)} · заметок: {len(findings) - len(warns)} · файл {escape(f['name'])}"
    st.markdown(
        f'<div class="pf-verdict {cls}"><div class="ico">{ico}</div><div>'
        f'<p class="ttl">{escape(report["verdict"])}</p><p class="sub">{sub}</p></div></div>',
        unsafe_allow_html=True,
    )
with top_r:
    st.button("↩️ Новая проверка", on_click=reset, use_container_width=True, type="primary")

col_img, col_facts = st.columns([2, 3], gap="large")
with col_img:
    st.image(data, use_container_width=True)
    if source and source.startswith("http"):
        short = source if len(source) <= 60 else source[:57] + "…"
        st.caption(f"Источник: [{short}]({source})")
        st.caption("ℹ️ Сайты обычно пережимают фото и стирают метаданные.")
    elif source:
        st.caption(f"Источник: {source}")

with col_facts:
    p = ai["ml_probability"]
    if ai["signals"]:
        ai_meta, ai_lvl = f"Найдены ({ai['generator'] or 'генератор'})", "bad"
    else:
        ai_meta, ai_lvl = "Не найдены", ""
    if p is not None:
        ai_ml = f"{round(p * 100)}% вероятность ИИ"
        ai_ml_lvl = "bad" if p >= 0.7 else ("warn" if p >= 0.3 else "")
    else:
        ai_ml, ai_ml_lvl = ("выключен" if ai["ml_available"] else "не установлен"), ""
    soft_lvl = "warn" if "EDITED" in codes else ""
    date_lvl = "warn" if "MODIFIED_AFTER_CAPTURE" in codes else ""
    gps = f"{s['latitude']}, {s['longitude']}" if s["latitude"] is not None else "—"
    st.markdown(
        '<div class="pf-grid">'
        + fact("Устройство", s["device"] or "—")
        + fact("Программа", s["software"] or "—", soft_lvl)
        + fact("Снято", fmt_date(s["date_taken"]), date_lvl)
        + fact("Изменено", fmt_date(s["date_modified"]), date_lvl)
        + fact("GPS", gps)
        + fact("Формат", f"{f['format']} · {f['resolution'].replace('x', '×')} · {f['size_bytes'] / 1024:.0f} КБ")
        + fact("ИИ: метаданные", ai_meta, ai_lvl)
        + fact("ИИ: нейросеть", ai_ml, ai_ml_lvl)
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(f'<p class="pf-muted" style="margin-top:.6rem">SHA-256: <code>{h["sha256"][:32]}…</code></p>',
                unsafe_allow_html=True)

st.write("")
names = [f"🚨 Выводы ({len(findings)})", "🤖 Проверка на ИИ"]
if s["latitude"] is not None:
    names.append("📍 Карта")
names += ["📋 Все метаданные", "🔐 Хэши", "📄 Отчёт"]
tabs = dict(zip(names, st.tabs(names)))

with tabs[names[0]]:
    for x in findings:
        icon = "⚠️" if x["level"] == "warning" else "ℹ️"
        st.markdown(f'<div class="pf-find {x["level"]}">{icon} {escape(x["message"])}</div>',
                    unsafe_allow_html=True)
    if not findings:
        st.success("Замечаний нет.")

with tabs["🤖 Проверка на ИИ"]:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Слой 1 · следы в метаданных**")
        if ai["signals"]:
            for sig in ai["signals"]:
                st.markdown(f"- {escape(sig)}")
        else:
            st.markdown("Следов генераторов не найдено.")
        st.caption("Ищем параметры Stable Diffusion/ComfyUI, метку IPTC «создано ИИ», подпись C2PA, "
                   "генератор в поле Software.")
    with c2:
        st.markdown("**Слой 2 · нейросеть-детектор**")
        if p is not None:
            st.metric("Вероятность ИИ-генерации", f"{round(p * 100)}%")
            st.progress(p)
            if ai["small_image"]:
                st.caption("Изображение меньше 256 px — оценка ненадёжна.")
        elif not ai["ml_available"]:
            st.info("Не установлен. `pip install -r requirements-ml.txt`, затем перезапустите приложение.")
        else:
            st.info("Выключен в настройках слева.")
    st.caption("⚠️ Детекторы ИИ ошибаются: это вероятность, а не доказательство. "
               "Отсутствие следов в метаданных ничего не гарантирует.")

if "📍 Карта" in tabs:
    with tabs["📍 Карта"]:
        st.map(pd.DataFrame({"lat": [s["latitude"]], "lon": [s["longitude"]]}), zoom=13)
        st.markdown(f"[Открыть в Google Maps](https://maps.google.com/?q={s['latitude']},{s['longitude']})")

with tabs["📋 Все метаданные"]:
    rows = (list(report["exif"].items())
            + [("GPS " + k, v) for k, v in report["gps"].items()]
            + [("Текст " + k, v) for k, v in report["text"].items()])
    if rows:
        st.dataframe(pd.DataFrame(rows, columns=["Тег", "Значение"]), use_container_width=True, hide_index=True)
    else:
        st.info("Метаданных нет — файл, скорее всего, прошёл через мессенджер или соцсеть.")

with tabs["🔐 Хэши"]:
    st.code(f"MD5:     {h['md5']}\nSHA-1:   {h['sha1']}\nSHA-256: {h['sha256']}")
    st.caption("Цифровой отпечаток файла: если изменить хоть один байт, хэш станет другим. "
               "Фиксируем его, чтобы доказать, что улику не меняли после изъятия.")

with tabs["📄 Отчёт"]:
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("📄 Скачать TXT", report_to_text(report), file_name=f"report_{name}.txt",
                       use_container_width=True, type="primary")
    d2.download_button("🧾 Скачать JSON", report_to_json(report), file_name=f"report_{name}.json",
                       use_container_width=True)
    st.code(report_to_text(report), language=None)
