"""Веб-интерфейс PhotoForensics (Streamlit)."""

import pandas as pd
import streamlit as st

from forensics import FetchError, build_report, fetch_image, report_to_json, report_to_text
from forensics.ai_detect import DEFAULT_MODEL, ml_available

LEVEL_VIEW = {"warning": st.warning, "info": st.info}
TYPES = ["jpg", "jpeg", "png", "tiff", "tif", "webp"]

st.set_page_config(page_title="PhotoForensics", page_icon="🕵️", layout="centered")
st.title("🕵️ PhotoForensics")
st.caption("Криминалистический анализ фото: метаданные, хэши, GPS и проверка на ИИ-генерацию")

with st.sidebar:
    st.header("⚙️ Настройки")
    has_ml = ml_available()
    use_ml = st.toggle("🤖 Нейросетевая проверка на ИИ", value=has_ml, disabled=not has_ml)
    if has_ml:
        st.caption(f"Модель: `{DEFAULT_MODEL}`. Первый запуск скачивает её (~800 МБ).")
    else:
        st.caption("Чтобы включить, установи: `pip install -r requirements-ml.txt`")
    st.caption("Проверка по метаданным на ИИ работает всегда.")

tab_file, tab_url, tab_cam = st.tabs(["📁 Файл", "🔗 Ссылка с сайта", "📷 Камера"])

with tab_file:
    up = st.file_uploader("Загрузите фото (улику)", type=TYPES)
    if up and st.session_state.get("up_id") != up.file_id:
        st.session_state["up_id"] = up.file_id
        st.session_state["photo"] = (up.getvalue(), up.name, None)

with tab_url:
    st.caption("Прямая ссылка на картинку или ссылка на страницу (объявление, пост, статья) — "
               "возьмём её главное изображение.")
    with st.form("url_form", clear_on_submit=False):
        url = st.text_input("Ссылка", placeholder="https://…")
        go = st.form_submit_button("Скачать и проверить")
    if go and url:
        with st.spinner("Скачиваем изображение…"):
            try:
                st.session_state["photo"] = fetch_image(url)
            except FetchError as e:
                st.error(str(e))

with tab_cam:
    shot = st.camera_input("Сделать снимок")
    if shot and st.session_state.get("cam_id") != shot.file_id:
        st.session_state["cam_id"] = shot.file_id
        st.session_state["photo"] = (shot.getvalue(), "camera.jpg", "камера браузера")

if "photo" not in st.session_state:
    st.info("Загрузите фото, вставьте ссылку или сделайте снимок — покажем устройство, даты, программу, "
            "GPS, цифровой отпечаток и признаки генерации нейросетью.")
    st.stop()

data, name, source = st.session_state["photo"]


@st.cache_data(show_spinner=False, max_entries=20)
def analyze(data: bytes, name: str, source, use_ml: bool):
    return build_report(data, name, use_ml=use_ml, source=source)


try:
    with st.spinner("Анализируем…" + (" (нейросеть может думать несколько секунд)" if use_ml else "")):
        report = analyze(data, name, source, use_ml)
except Exception as e:
    st.error(f"Не удалось прочитать файл как изображение: {e}")
    st.stop()

st.image(data, width=360)
if source and source.startswith("http"):
    short = source if len(source) <= 80 else source[:77] + "…"
    st.caption(f"Источник: [{short}]({source})")
    st.caption("ℹ️ Сайты и мессенджеры обычно пережимают фото и стирают метаданные — "
               "их отсутствие здесь нормально.")

st.subheader("🔐 Цифровой отпечаток улики")
h = report["hashes"]
st.code(f"MD5:     {h['md5']}\nSHA-1:   {h['sha1']}\nSHA-256: {h['sha256']}")

st.subheader("📋 Основное")
f, s = report["file"], report["summary"]
main = {
    "Файл": f["name"],
    "Размер": f"{f['size_bytes'] / 1024:.1f} КБ",
    "Формат": f["format"],
    "Разрешение": f["resolution"].replace("x", " × "),
    "Устройство": s["device"] or "—",
    "Дата съёмки": s["date_taken"] or "—",
    "Дата изменения": s["date_modified"] or "—",
    "Программа": s["software"] or "—",
}
st.table(pd.DataFrame(main.items(), columns=["Поле", "Значение"]))

st.subheader("🤖 Проверка на ИИ-генерацию")
ai = report["ai"]
c1, c2 = st.columns(2)
with c1:
    st.metric("Следы ИИ в метаданных", "Найдены" if ai["signals"] else "Нет",
              help="PNG-параметры Stable Diffusion/ComfyUI, метка IPTC, C2PA, поле Software")
    if ai["generator"]:
        st.caption(f"Генератор: **{ai['generator']}**")
with c2:
    p = ai["ml_probability"]
    if p is not None:
        st.metric("Нейросеть-детектор", f"{round(p * 100)}% ИИ")
        st.progress(p)
    elif not ai["ml_available"]:
        st.metric("Нейросеть-детектор", "выкл.")
        st.caption("Нужен `requirements-ml.txt`")
    else:
        st.metric("Нейросеть-детектор", "выкл.")
st.caption("⚠️ Детекторы ИИ ошибаются: это вероятность, а не доказательство. "
           "Отсутствие следов в метаданных ничего не гарантирует.")

st.subheader("🚨 Выводы эксперта")
for x in report["findings"]:
    LEVEL_VIEW.get(x["level"], st.info)(x["message"])
if any(x["level"] == "warning" for x in report["findings"]):
    st.error(report["verdict"])
else:
    st.success(report["verdict"])

if s["latitude"] is not None:
    st.subheader("📍 Место съёмки")
    st.map(pd.DataFrame({"lat": [s["latitude"]], "lon": [s["longitude"]]}), zoom=13)
    st.markdown(f"[Открыть в Google Maps](https://maps.google.com/?q={s['latitude']},{s['longitude']})")

with st.expander("Все метаданные"):
    rows = (list(report["exif"].items())
            + [("GPS " + k, v) for k, v in report["gps"].items()]
            + [("Текст " + k, v) for k, v in report["text"].items()])
    if rows:
        st.dataframe(pd.DataFrame(rows, columns=["Тег", "Значение"]), use_container_width=True)
    else:
        st.write("Пусто")

d1, d2 = st.columns(2)
d1.download_button("📄 Отчёт (TXT)", report_to_text(report), file_name=f"report_{name}.txt")
d2.download_button("🧾 Отчёт (JSON)", report_to_json(report), file_name=f"report_{name}.json")
