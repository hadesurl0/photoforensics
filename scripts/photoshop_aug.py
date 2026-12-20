"""«Фотошоп» для реальных фото: правки, которые НЕ делают картинку сгенерированной.

Используется при обучении PF-Detect (реальное + обработка = всё ещё «не ИИ») и для замера
ложных срабатываний на отретушированных фото.
"""
import io
import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

EDITS = ["retouch", "grade", "sharpen", "vignette", "text", "splice", "hdr", "filter"]


def _retouch(im, r):  # сглаживание кожи: размытие с сохранением краёв, смешанное с оригиналом
    sm = im.filter(ImageFilter.GaussianBlur(r.uniform(2, 5)))
    edges = im.convert("L").filter(ImageFilter.FIND_EDGES).filter(ImageFilter.GaussianBlur(2))
    mask = Image.eval(edges, lambda v: 255 - min(255, v * 4))
    out = Image.composite(sm, im, mask)
    return Image.blend(im, out, r.uniform(.5, .9))


def _grade(im, r):  # цветокор: кривые, тёплый/холодный сдвиг, насыщенность, контраст
    a = np.asarray(im).astype(np.float32) / 255
    g = r.uniform(.7, 1.4)
    a = a ** g
    shift = np.array([r.uniform(-.08, .08), r.uniform(-.05, .05), r.uniform(-.08, .08)])
    a = np.clip(a + shift, 0, 1)
    out = Image.fromarray((a * 255).astype(np.uint8))
    out = ImageEnhance.Color(out).enhance(r.uniform(.6, 1.6))
    return ImageEnhance.Contrast(out).enhance(r.uniform(.8, 1.4))


def _sharpen(im, r):
    return im.filter(ImageFilter.UnsharpMask(radius=r.uniform(1, 3), percent=r.randint(80, 250), threshold=2))


def _vignette(im, r):
    w, h = im.size
    y, x = np.ogrid[:h, :w]
    d = ((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2
    k = 1 - r.uniform(.2, .5) * np.clip(d, 0, 1.5)
    a = np.asarray(im).astype(np.float32) * k[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _text(im, r):
    im = im.copy()
    d = ImageDraw.Draw(im)
    w, h = im.size
    size = max(14, h // r.randint(8, 16))
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        f = ImageFont.load_default(size=size)
    words = r.choice(["SALE -50%", "когда пятница", "NEW", "Almaty 2026", "лол", "@photo", "WOW"])
    x, y = r.randint(0, max(1, w // 3)), r.choice([h // 20, h - h // 5])
    d.text((x, y), words, font=f, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
    return im


def _splice(im, r, donor=None):  # вставка куска другого (или этого же) реального фото
    src = donor or im
    w, h = im.size
    pw, ph = int(w * r.uniform(.2, .4)), int(h * r.uniform(.2, .4))
    sx, sy = r.randint(0, max(0, src.width - pw)), r.randint(0, max(0, src.height - ph))
    patch = src.crop((sx, sy, sx + pw, sy + ph))
    out = im.copy()
    out.paste(patch, (r.randint(0, w - pw), r.randint(0, h - ph)))
    return out


def _hdr(im, r):
    det = im.filter(ImageFilter.DETAIL).filter(ImageFilter.EDGE_ENHANCE_MORE)
    return ImageEnhance.Color(Image.blend(im, det, r.uniform(.4, .8))).enhance(r.uniform(1.1, 1.5))


def _filter(im, r):  # «инстаграм»: выцветание, зерно, смещение тонов
    a = np.asarray(im).astype(np.float32)
    a = a * r.uniform(.8, .95) + r.uniform(10, 40)
    a += np.random.default_rng(r.randint(0, 1 << 30)).normal(0, r.uniform(2, 8), a.shape)
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return ImageEnhance.Color(out).enhance(r.uniform(.5, 1.2))


FN = {"retouch": _retouch, "grade": _grade, "sharpen": _sharpen, "vignette": _vignette, "text": _text,
      "splice": _splice, "hdr": _hdr, "filter": _filter}


def photoshop(im, seed, kinds=None, n=None):
    """Случайная цепочка из 1–3 правок, затем пересохранение JPEG (как экспорт из редактора)."""
    r = random.Random(seed)
    im = im.convert("RGB")
    kinds = kinds or r.sample(EDITS, n or r.randint(1, 3))
    for k in kinds:
        im = FN[k](im, r)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=r.randint(70, 95))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), kinds
