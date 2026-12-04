"""Анализ пикселей: поиск следов монтажа.

Методы взяты из классических работ по пассивной криминалистике изображений:

* **ELA** — Error Level Analysis (N. Krawetz, «A Picture's Worth…», 2007).
  Пересохраняем JPEG с известным качеством и смотрим разницу: вставленный
  фрагмент, сжатый иначе, «светится» сильнее остального кадра.
* **Шумовая карта** — оценка локального уровня шума по высокочастотному
  остатку вейвлета (робастная оценка σ = MAD/0.6745, Donoho 1995), как в
  работах о несогласованности шума: Mahdian & Saic 2009, Lyu, Pan & Zhang 2014.
  У склейки из разных камер/кадров разный шум.
* **Copy-move** — поиск клонированных областей по ключевым точкам SIFT с
  обобщённым тестом g2NN и проверкой геометрии через RANSAC
  (Amerini et al., IEEE TIFS 2011; сравнение методов — Christlein et al. 2012).
* **Таблицы квантования JPEG** — оценка качества сжатия по таблицам
  (как в JPEGsnoop / работах Farid) и признак двойного сжатия.

Ни один метод не даёт «приговор»: это индикаторы, которые эксперт трактует
вместе (рекомендации SWGDE по аутентификации изображений).
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

MAX_SIDE = 1600          # большие фото уменьшаем — иначе медленно на CPU
ELA_QUALITY = 95
BLOCK = 16

# Стандартная таблица квантования яркости IJG (ITU-T T.81, Annex K)
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=float)


@dataclass
class PixelReport:
    width: int
    height: int
    ela_map: Optional[Image.Image] = None       # тепловая карта ELA
    ela_overlay: Optional[Image.Image] = None
    ela_score: float = 0.0                      # насколько выбиваются «горячие» блоки
    ela_hot_share: float = 0.0                  # доля подозрительных блоков
    ela_applicable: bool = True
    noise_map: Optional[Image.Image] = None
    noise_score: float = 0.0
    noise_hot_share: float = 0.0
    copymove_image: Optional[Image.Image] = None
    copymove_matches: int = 0
    copymove_inliers: int = 0
    jpeg_quality: Optional[int] = None
    jpeg_tables: int = 0
    jpeg_standard: Optional[bool] = None
    notes: List[str] = field(default_factory=list)

    @property
    def copymove_found(self) -> bool:
        # совпадения должны подчиняться одному аффинному преобразованию (RANSAC);
        # у повторяющихся текстур (плитка, окна) инлаеров мало относительно всех пар
        return (self.copymove_inliers >= 10
                and self.copymove_inliers >= 0.6 * max(self.copymove_matches, 1))

    @property
    def ela_suspicious(self) -> bool:
        # автоматический порог ELA ненадёжен (проверено на тестах, см. Korus 2018):
        # флаг ставим только при очень резком локальном выбросе
        return self.ela_applicable and self.ela_score >= 15 and 0.003 <= self.ela_hot_share <= 0.08

    @property
    def noise_suspicious(self) -> bool:
        # на нашем тесте шумовая оценка давала столько же срабатываний на чистых
        # фото, сколько на склейках, — поэтому карта шума только для глаз эксперта
        return False

    def to_dict(self) -> dict:
        return {
            "ela_score": round(self.ela_score, 2), "ela_hot_share": round(self.ela_hot_share, 4),
            "ela_applicable": self.ela_applicable, "ela_suspicious": self.ela_suspicious,
            "noise_score": round(self.noise_score, 2), "noise_hot_share": round(self.noise_hot_share, 4),
            "noise_suspicious": self.noise_suspicious,
            "copymove_matches": self.copymove_matches, "copymove_inliers": self.copymove_inliers,
            "copymove_found": self.copymove_found,
            "jpeg_quality": self.jpeg_quality, "jpeg_standard_tables": self.jpeg_standard,
            "notes": self.notes,
        }


# ------------------------------------------------------------------ helpers
def _colormap(v: np.ndarray) -> np.ndarray:
    """Простая палитра «inferno-like» без matplotlib: 0 → чёрный, 1 → жёлтый."""
    v = np.clip(v, 0, 1)[..., None]
    stops = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], float)
    pos = v * (len(stops) - 1)
    lo = np.floor(pos).astype(int).clip(0, len(stops) - 2)
    t = pos - lo
    out = stops[lo[..., 0]] * (1 - t) + stops[lo[..., 0] + 1] * t
    return out.astype(np.uint8)


def _block_mean(a: np.ndarray, b: int) -> np.ndarray:
    h, w = a.shape[0] // b * b, a.shape[1] // b * b
    a = a[:h, :w]
    return a.reshape(h // b, b, w // b, b).mean(axis=(1, 3))


def _robust_z(x: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    med = np.median(x)
    mad = max(np.median(np.abs(x - med)) * 1.4826, floor)
    return (x - med) / mad


def _outlier_stats(z: np.ndarray, thr: float) -> Tuple[float, float]:
    hot = z > thr
    share = float(hot.mean())
    score = float(np.percentile(z, 99.5)) if z.size else 0.0
    return score, share


def _upscale(m: np.ndarray, size: Tuple[int, int]) -> Image.Image:
    return Image.fromarray(_colormap(m)).resize(size, Image.NEAREST)


def _norm(m: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(m, 1), np.percentile(m, 99.7)
    return (m - lo) / (hi - lo + 1e-6)


# ------------------------------------------------------------------ JPEG
def jpeg_tables(img: Image.Image) -> Tuple[Optional[int], int, Optional[bool]]:
    """Оценка качества по таблице яркости (обратная формула IJG)."""
    q = getattr(img, "quantization", None)
    if not q:
        return None, 0, None
    table = np.array(q.get(0, list(q.values())[0]), dtype=float)
    if table.size != 64:
        return None, len(q), None
    scale = np.median(table / STD_LUMA) * 100
    quality = int(round(100 - scale / 2)) if scale <= 100 else int(round(5000 / scale))
    quality = max(1, min(100, quality))
    s = (5000 / quality) if quality < 50 else (200 - 2 * quality)
    std = np.clip(np.floor((STD_LUMA * s + 50) / 100), 1, 255)
    standard = bool(np.abs(std - table).max() <= 1)
    return quality, len(q), standard


# ------------------------------------------------------------------ ELA
def ela(img: Image.Image, quality: int = ELA_QUALITY):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    re = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    diff = np.abs(np.asarray(img, np.int16) - np.asarray(re, np.int16)).max(axis=2).astype(float)
    blocks = _block_mean(diff, BLOCK)
    # нормируем на текстуру: гладкие области дают малую ошибку при любом монтаже
    gray = np.asarray(img.convert("L"), float)
    tex = _block_mean(np.abs(np.diff(gray, axis=1, append=gray[:, -1:])), BLOCK) + 2.0
    ratio = blocks / tex
    score, share = _outlier_stats(_robust_z(ratio, floor=max(0.1 * float(np.median(ratio)), 0.02)), 4.0)
    vis = np.clip(_norm(diff), 0, 1) ** 0.5   # гамма, чтобы слабые различия были видны
    return vis, score, share


# ------------------------------------------------------------------ шум
def noise_map(img: Image.Image):
    """σ шума по диагональной подполосе Хаара, MAD-оценка в блоках 32×32."""
    g = np.asarray(img.convert("L"), float)
    h, w = g.shape[0] // 2 * 2, g.shape[1] // 2 * 2
    g = g[:h, :w]
    hh = (g[0::2, 0::2] - g[0::2, 1::2] - g[1::2, 0::2] + g[1::2, 1::2]) / 2.0
    b = 16                                   # 16 в подполосе = 32 пикселя
    H, W = hh.shape[0] // b * b, hh.shape[1] // b * b
    blk = np.abs(hh[:H, :W]).reshape(H // b, b, W // b, b).transpose(0, 2, 1, 3).reshape(H // b, W // b, -1)
    sigma = np.median(blk, axis=2) / 0.6745
    # исключаем пересвеченные/провалы и слишком гладкие блоки — там оценка шума ненадёжна
    lum = _block_mean(g, 32)[: sigma.shape[0], : sigma.shape[1]]
    valid = (lum > 15) & (lum < 240)
    s = np.log(sigma + 0.5)
    z = np.zeros_like(s)
    if valid.sum() > 10:
        z[valid] = _robust_z(s[valid], floor=0.15)
    score, share = _outlier_stats(np.abs(z[valid]) if valid.any() else z, 3.5)
    return _norm(s), score, share


# ------------------------------------------------------------------ copy-move
def copy_move(img: Image.Image, max_kp: int = 4000):
    try:
        import cv2
    except Exception:
        return None, 0, 0, "OpenCV не установлен — copy-move пропущен"
    rgb = np.asarray(img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=max_kp)
    kps, des = sift.detectAndCompute(gray, None)
    if des is None or len(kps) < 20:
        return None, 0, 0, None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn = matcher.knnMatch(des, des, k=min(10, len(kps)))
    src, dst = [], []
    min_dist = max(20.0, 0.03 * max(gray.shape))
    for ms in knn:
        ms = [m for m in ms if m.trainIdx != m.queryIdx]
        # g2NN (Amerini 2011): берём все соседи, пока d_i / d_{i+1} < T
        for i in range(len(ms) - 1):
            if ms[i].distance >= 0.5 * ms[i + 1].distance:
                break
            p = np.array(kps[ms[i].queryIdx].pt)
            q = np.array(kps[ms[i].trainIdx].pt)
            if np.linalg.norm(p - q) > min_dist and ms[i].queryIdx < ms[i].trainIdx:
                src.append(p)
                dst.append(q)
    n = len(src)
    if n < 4:
        return None, n, 0, None
    src_a, dst_a = np.float32(src), np.float32(dst)
    M, mask = cv2.estimateAffine2D(src_a, dst_a, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    inl = int(mask.sum()) if mask is not None else 0
    vis = rgb.copy()
    for (p, q), ok in zip(zip(src_a, dst_a), (mask.ravel() if mask is not None else [0] * n)):
        color = (255, 59, 48) if ok else (255, 204, 0)
        cv2.line(vis, tuple(int(v) for v in p), tuple(int(v) for v in q), color, 2, cv2.LINE_AA)
        cv2.circle(vis, tuple(int(v) for v in p), 4, color, -1)
        cv2.circle(vis, tuple(int(v) for v in q), 4, color, -1)
    return Image.fromarray(vis), n, inl, None


# ------------------------------------------------------------------ main
def analyze(data: bytes, do_copymove: bool = True) -> PixelReport:
    src = Image.open(io.BytesIO(data))
    fmt = (src.format or "").upper()
    quality, ntables, standard = jpeg_tables(src) if fmt == "JPEG" else (None, 0, None)
    from PIL import ImageOps
    img = ImageOps.exif_transpose(src).convert("RGB")
    w0, h0 = img.size
    if max(img.size) > MAX_SIDE:
        k = MAX_SIDE / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    rep = PixelReport(w0, h0, jpeg_quality=quality, jpeg_tables=ntables, jpeg_standard=standard)
    if fmt != "JPEG":
        rep.ela_applicable = False
        rep.notes.append(f"Файл {fmt or 'без формата'} — не JPEG: ELA показывает только первое сжатие, "
                         "вывод по нему не делаем (метод рассчитан на повторное JPEG-сжатие).")
    if fmt == "JPEG" and quality and quality < ELA_QUALITY - 10:
        rep.notes.append(f"Качество JPEG ≈{quality}: сильное сжатие (мессенджер/соцсеть) "
                         "сглаживает следы монтажа, ELA менее чувствителен.")
    if standard is False:
        rep.notes.append("Таблицы квантования не стандартные (IJG): файл сохранён камерой "
                         "или редактором со своими таблицами — смотрим поле Software.")

    vis, rep.ela_score, rep.ela_hot_share = ela(img)
    rep.ela_map = Image.fromarray(_colormap(vis))
    rep.ela_overlay = Image.blend(img, rep.ela_map, 0.6)
    nm, rep.noise_score, rep.noise_hot_share = noise_map(img)
    rep.noise_map = _upscale(nm, img.size)
    if do_copymove:
        rep.copymove_image, rep.copymove_matches, rep.copymove_inliers, note = copy_move(img)
        if note:
            rep.notes.append(note)
    return rep
