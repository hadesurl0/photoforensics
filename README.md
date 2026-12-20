# 🔬 PhotoForensics

**Лаборатория криминалистики изображений.** Загружаешь фото (файлом, ссылкой или с камеры) и получаешь ответ на три вопроса эксперта: **откуда фото, монтировали ли его и не нейросеть ли это**, плюс готовое **PDF-заключение** с хэшами и цепочкой хранения.

Учебный проект по дисциплине «Цифровая криминалистика», МУИТ (IITU), Алматы.
Онлайн-версия: **https://photoforensics.vercel.app** (сайт на Vercel, нейросеть и анализ — на [Hugging Face Space](https://huggingface.co/spaces/hades12322/photoforensics))

## Пять независимых проверок

Каждый модуль повторяет метод из научной статьи или стандарта: та же процедура, те же веса моделей, что у авторов.

| Модуль | Что делает | Основа |
|---|---|---|
| Хэши + цепочка хранения | MD5/SHA-1/SHA-256 при получении и повторно перед выдачей заключения, журнал действий | ISO/IEC 27037:2012, NIST FIPS 180-4 |
| Метаданные | EXIF/XMP/PNG: устройство, редактор, даты, GPS, следы генераторов (A1111, ComfyUI, IPTC `trainedAlgorithmicMedia`) | SWGDE Image Authentication, CIPA DC-008 |
| **C2PA** | Криптопроверка Content Credentials: подпись COSE, цепочка сертификата до **C2PA Trust List**, хэш-привязка к пикселям, история правок | C2PA Spec 2.x, официальный SDK `c2pa-rs` |
| **Пиксели** | ELA (тепловая карта), карта шума, **copy-move** (SIFT + g2NN + RANSAC), качество JPEG по таблицам квантования | Krawetz 2007; Lyu et al. IJCV 2014; Amerini et al. IEEE TIFS 2011 |
| **Нейросеть PF-Detect** | Наш детектор ИИ: замороженный энкодер PE-Core-L (Meta) + линейный слой, обучен по рецепту SSAFE на OpenFake 2026 и Reddit; тепловая карта «где ИИ»; вывод по словесной шкале | Lee et al., *SSAFE*, KAIST 2026; OpenFake v2 (McGill/Mila); ENFSI 2015 |

### Детектор ИИ PF-Detect (наша модель)

Рецепт из статьи SSAFE (Lee et al., KAIST, 2026): большой **замороженный** мультимодальный энкодер + **линейный** классификатор поверх его признаков. Такой детектор не переобучается на артефакты конкретных генераторов и поэтому лучше переносится на новые.

- **Данные.** [OpenFake v2](https://huggingface.co/datasets/ComplexDataLab/OpenFake) (CC-BY-NC-4.0): 12 000 картинок из train (75 генераторов от SD 1.5 до GPT-Image-1, Flux 1.1 Pro, Midjourney 6; реальные — LAION, Pexels). Плюс 6 139 картинок из Reddit-части, где ни один ID не пересекается с тестом.
- **Устойчивость.** Каждая картинка дублируется «как из мессенджера»: уменьшение 0.5–1.0 и JPEG 50–95.
- **Энкодеры.** Сравнили 4 замороженных: PE-Core-L/14-336, PE-Core-B/16, SigLIP2-SO400M, CLIP ViT-L/14. Лучший — **PE-Core-L**, как и у авторов SSAFE.
- **Обучение.** Эмбеддинги считались на GPU (Hugging Face Jobs, L4, ~1 ч), логистическая регрессия — на CPU за минуту. Код: `scripts/extract_embeddings.py`, `scripts/train_probe.py`. Веса головы — `forensics/weights/pfdetect.json` (30 КБ).
- **Тепловая карта.** 9 перекрывающихся окон, каждое оценивает детектор (`pfdetect.heatmap`).

## Точность

Тест — части OpenFake, которые модель **не видела**. `core/test` — новые генераторы: GPT-Image-1.5 и 2, Nano Banana Pro, Midjourney 7, Z-Image, Flux.2, Veo-3, Sora-2, Seedream 5 и реальные ImageNet и DOCCI. `reddit/test` — картинки «из дикой природы»: мемы, скриншоты, кадры из видео.

| Набор | n | Accuracy | ROC-AUC | Accuracy после JPEG + ресайза |
|---|---|---|---|---|
| OpenFake core/test (новые генераторы) | 4 070 | **95.3%** | **0.997** | 91.9% |
| OpenFake reddit/test | 2 009 | **98.1%** | **0.997** | 97.0% |
| reddit/test без «двойников» из обучения (cos < 0.9) | 1 612 | **97.8%** | — | 96.7% |

**Старая модель против новой** на одних и тех же 331 картинке из теста OpenFake (`scripts/evaluate.py`, CPU, как на сайте):

| | B-Free + SwinV2 (было) | PF-Detect (стало) |
|---|---|---|
| Accuracy | 83.1% | **90.6%** |
| Recall (ловим ИИ) | 73.0% | **87.3%** |
| Новые генераторы: accuracy / recall | 85.8% / 74.3% | **95.5% / 94.1%** |
| ROC-AUC | 0.943 | **0.985** |
| Специфичность (реальные фото не обвиняем) | **99.2%** | 96.1% |

*(Сравнение сделано до дообучения на Reddit; после него Reddit вырос с 79.9% до 98.1%.)*

**Честно об ограничениях:**
- Хуже всего ловятся «дизайнерские» генераторы с плоской графикой: Recraft (37%), Ideogram (69%).
- На старом наборе Robo-140 у PF-Detect 84.3%. «Реальные портреты» там — выровненные лица 1024×1024 в формате FFHQ, на таких учат StyleGAN, и модель принимает их за ИИ. Картины WikiArt — 50%.
- Старая B-Free + SwinV2 давала на Robo-140 89%, но её подбирали прямо на этом наборе. Для неё это оптимистичная оценка, а для PF-Detect это чужие данные.
- Поэтому нейросеть — **один из пяти** признаков, а не приговор. C2PA и метаданные доказывают происхождение там, где пиксельный детектор сомневается.

Старые детекторы (B-Free, SwinV2, Community Forensics) остались в коде для сравнения: `PHOTOFORENSICS_DETECTORS=bfree,swinv2`. Их прежний замер на Robo-140 — в `eval_results/metrics.json`.

**Пиксельные методы** (49 реальных фото → чистая версия, склейка, copy-move; `scripts/eval_pixels.py`):

| Метод | Чистые фото (ложные срабатывания) | Склейка | Copy-move |
|---|---|---|---|
| Copy-move (SIFT + RANSAC) | **0 / 49** | 0 / 49 | **36 / 49 (73%)** |
| ELA, автоматический порог | 0 / 49 | 2 / 49 | 0 / 49 |

Вывод: copy-move работает надёжно и без ложных тревог. ELA и карта шума — **визуальные** инструменты эксперта, автоматический порог по ним почти не ловит склейки (это совпадает с выводами Korus 2018 о классических JPEG-методах), поэтому в вердикт они попадают только при очень резком выбросе. Локализацию склеек на уровне SOTA даёт TruFor (CVPR 2023) — следующий шаг.

Воспроизвести:
```bash
python scripts/evaluate.py data/evalset --detectors pfdetect,bfree,swinv2 --jpeg 75
python scripts/train_probe.py --emb data/emb          # эмбеддинги: hf.co/datasets/hades12322/photoforensics-embeddings
python scripts/eval_pixels.py data/evalset --n 49
```

## Быстрый старт

Python 3.10+ (на 3.9 всё работает, кроме проверки подписи C2PA — её SDK требует 3.10).

```bash
git clone https://github.com/hadesurl0/photoforensics.git
cd photoforensics
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt                      # всё, включая нейросети (~1.5 ГБ)
# или pip install -r requirements.txt                   # без нейросетей
uvicorn server:app --port 8000                          # сайт: http://localhost:8000
# старый интерфейс тоже работает: streamlit run app.py
```

Первая нейросетевая проверка скачивает энкодер PE-Core-L (1.3 ГБ, Hugging Face); голова PF-Detect уже лежит в репозитории. API с документацией: `http://localhost:8000/docs`. Примеры в `samples/` создаются автоматически.

### Командная строка

```bash
python -m forensics photo.jpg                                   # отчёт в консоль
python -m forensics photo.jpg --ml --pixels                     # все проверки
python -m forensics photo.jpg --pdf zakl.pdf --case 17 --examiner "Иванов И.И."
python -m forensics https://site.kz/photo.jpg --json            # по ссылке, JSON
```

### Тесты

```bash
pytest
```

## Структура

```
photoforensics/
├── server.py                 # бэкенд FastAPI + REST API
├── web/                      # фронтенд (HTML/CSS/JS без фреймворков)
├── app.py                    # старый интерфейс (Streamlit)
├── forensics/
│   ├── metadata.py           # EXIF, GPS
│   ├── hashing.py            # MD5 / SHA-1 / SHA-256
│   ├── provenance.py         # проверка подписи C2PA (c2pa-rs + C2PA Trust List)
│   ├── pixels.py             # ELA, шум, copy-move, таблицы JPEG
│   ├── detectors.py          # реестр детекторов: PF-Detect, B-Free, SwinV2, Community Forensics
│   ├── pfdetect.py           # наш детектор + тепловая карта
│   ├── weights/pfdetect.json # веса линейной головы
│   ├── ai_detect.py          # следы ИИ в метаданных + ансамбль
│   ├── analysis.py           # правила → выводы и вердикт
│   ├── report.py             # отчёт JSON/TXT, цепочка хранения
│   ├── report_pdf.py         # PDF-заключение эксперта
│   ├── fetch.py              # загрузка по ссылке (og:image, защита от SSRF)
│   └── __main__.py           # CLI
├── scripts/
│   ├── make_samples.py       # демо-файлы
│   ├── extract_embeddings.py # эмбеддинги OpenFake на GPU (HF Jobs)
│   ├── train_probe.py        # обучение PF-Detect и выбор энкодера
│   ├── evaluate.py           # замер точности детекторов ИИ
│   └── eval_pixels.py        # замер пиксельных методов
├── eval_results/             # метрики (detector_v3.json — PF-Detect, metrics.json, pixels.json)
├── space/Dockerfile          # сборка онлайн-версии на Hugging Face Spaces
└── tests/
```

## Демо-сценарий для защиты

1. **Примеры → «Взлом C2PA»**: подпись есть, но пиксели изменены после подписи → красный вердикт, видно, какой хэш не сошёлся.
2. **Примеры → «Подпись C2PA»**: доверенная подпись Adobe, история и ингредиенты.
3. **Примеры → «Copy-move»**: красные линии связывают клон и оригинал.
4. Картинка из ChatGPT (оригинал): C2PA покажет OpenAI и «сгенерировано ИИ»; после скриншота подписи уже нет — тут работает только ансамбль нейросетей (покажи, что метод вероятностный).
5. Фото с телефона: устройство, время, точка на карте. После Telegram — метаданных нет.
6. Вкладка **«Заключение»** → PDF с номером дела, хэшами и цепочкой хранения.

## Ограничения

- Отсутствие признаков не доказывает подлинность. Метаданные можно подделать.
- Детекторы ИИ вероятностные: ошибаются на новых генераторах, маленьких и сильно пережатых картинках.
- ELA работает только для JPEG и интерпретируется глазами эксперта.
- B-Free распространяется по некоммерческой лицензии GRIP — для учебного проекта это допустимо.

## Команда

Мирланов Айдархан · Жумаханова Камила · Мурат Ринат

## Стек

Python · Streamlit · Pillow · NumPy · OpenCV · PyTorch + timm · c2pa-python · ReportLab · pytest
