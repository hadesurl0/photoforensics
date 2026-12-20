"""PF-Detect — собственный детектор ИИ PhotoForensics.

Рецепт из статьи SSAFE (Lee et al., KAIST 2026, arXiv:2606.08634): замороженный
мультимодальный энкодер + линейный классификатор. Обучен нами на OpenFake v2
(McGill/Mila, 2026): GPT Image, Nano Banana, Flux, Midjourney, Imagen, Seedream и
десятки других генераторов, плюс реальные фото LAION/Pexels; половина обучающих
картинок — пережатые копии (JPEG 50–95, уменьшение), чтобы детектор не терялся
после мессенджеров. Скрипты: scripts/extract_embeddings.py, scripts/train_probe.py.

Веса линейной головы лежат в forensics/weights/pfdetect.json (несколько КБ), энкодер
скачивается из Hugging Face (timm) при первом запуске.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

WEIGHTS = Path(__file__).with_name("weights") / "pfdetect.json"


def available() -> bool:
    return WEIGHTS.exists()


@lru_cache(maxsize=1)
def _head():
    d = json.loads(WEIGHTS.read_text())
    return d, np.array(d["mean"], np.float32), np.array(d["std"], np.float32), np.array(d["w"], np.float32), float(d["b"])


@lru_cache(maxsize=1)
def _encoder():
    import timm
    import torch
    d = _head()[0]
    m = timm.create_model(d["encoder"], pretrained=True, num_classes=0).eval()
    cfg = timm.data.resolve_data_config({}, model=m)
    torch.set_grad_enabled(False)
    return m, timm.data.create_transform(**cfg)


def canon(img: Image.Image, short: int = 512) -> Image.Image:
    """Та же подготовка, что при обучении: RGB, короткая сторона ≤ 512."""
    img = img.convert("RGB")
    s = min(img.size)
    if s > short:
        k = short / s
        img = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.BICUBIC,
                         reducing_gap=3.0)
    return img


def _embed(imgs: List[Image.Image]) -> np.ndarray:
    import torch
    m, tf = _encoder()
    out = []
    with torch.inference_mode():  # режим градиентов в torch свой у каждого потока — выключаем здесь
        for i in range(0, len(imgs), 3):
            x = torch.stack([tf(im) for im in imgs[i:i + 3]])
            out.append(m(x).float().numpy())
    return np.concatenate(out)


def _prob(f: np.ndarray) -> np.ndarray:
    _, mu, sd, w, b = _head()
    f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
    z = (f - mu) / sd
    return 1 / (1 + np.exp(-(z @ w + b)))


def logit(img: Image.Image) -> float:
    p = float(_prob(_embed([canon(img)]))[0])
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def heatmap(img: Image.Image, grid: int = 3) -> Tuple[Optional[Image.Image], List[List[float]]]:
    """Карта «где модель видит ИИ»: перекрывающиеся окна (окно = 1/2 стороны, шаг 1/4)."""
    img = canon(img, 768)
    w, h = img.size
    cw, ch = max(64, w // 2), max(64, h // 2)
    xs = np.linspace(0, w - cw, grid).astype(int)
    ys = np.linspace(0, h - ch, grid).astype(int)
    crops, boxes = [], []
    for y in ys:
        for x in xs:
            crops.append(img.crop((x, y, x + cw, y + ch)))
            boxes.append((x, y))
    p = _prob(_embed(crops))
    acc = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for (x, y), v in zip(boxes, p):
        acc[y:y + ch, x:x + cw] += v
        cnt[y:y + ch, x:x + cw] += 1
    m = acc / np.maximum(cnt, 1)
    grid_vals = [[round(float(p[i * grid + j]), 3) for j in range(grid)] for i in range(grid)]
    # раскраска: зелёный (реальное) → жёлтый → красный (ИИ), полупрозрачно поверх фото
    r = np.clip(2 * m, 0, 1)
    g = np.clip(2 * (1 - m), 0, 1)
    color = np.stack([r * 255, g * 200, np.full_like(m, 40)], -1).astype(np.uint8)
    over = Image.blend(img, Image.fromarray(color).filter(__import__("PIL.ImageFilter", fromlist=["x"]).GaussianBlur(24)), 0.45)
    return over, grid_vals
