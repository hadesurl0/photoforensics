"""Веб-интерфейс PhotoForensics (Streamlit)."""

import pandas as pd
import streamlit as st

from forensics import build_report, report_to_json, report_to_text

LEVEL_VIEW = {"warning": st.warning, "info": st.info}

st.set_page_config(page_title="PhotoForensics", page_icon="🕵️", layout="centered")
st.title("🕵️ PhotoForensics")
st.caption("Криминалистический анализ метаданных фотографий")

file = st.file_uploader("Загрузите фото (улику)", type=["jpg", "jpeg", "png", "tiff", "tif", "webp"])

if not file:
    st.info("Загрузите фото, чтобы увидеть устройство, даты, программу, GPS и цифровой отпечаток файла.")
    st.stop()

data = file.getvalue()

try:
    report = build_report(data, file.name)
except Exception as e:
    st.error(f"Не удалось прочитать файл как изображение: {e}")
    st.stop()

st.image(data, width=360)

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
    rows = list(report["exif"].items()) + [("GPS " + k, v) for k, v in report["gps"].items()]
    if rows:
        st.dataframe(pd.DataFrame(rows, columns=["Тег", "Значение"]), use_container_width=True)
    else:
        st.write("Пусто")

c1, c2 = st.columns(2)
c1.download_button("📄 Отчёт (TXT)", report_to_text(report), file_name=f"report_{file.name}.txt")
c2.download_button("🧾 Отчёт (JSON)", report_to_json(report), file_name=f"report_{file.name}.json")
