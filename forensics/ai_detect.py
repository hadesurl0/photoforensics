"""Распознавание фото, сгенерированных нейросетями.

Два независимых способа:
1. Метаданные — следы генераторов (PNG-параметры Stable Diffusion/ComfyUI,
   метка IPTC «trainedAlgorithmicMedia», Content Credentials / C2PA, Software).
   Надёжно, если следы есть, но их легко удалить.
2. Нейросеть-классификатор (опционально, нужен requirements-ml.txt) —
   оценивает вероятность генерации по самим пикселям. Это вероятность, а не доказательство.
"""

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from io import BytesIO
from typing import List, Optional

from PIL import Image

DEFAULT_MODEL = os.environ.get("PHOTOFORENSICS_AI_MODEL", "haywoodsloan/ai-image-detector-deploy")

MIN_SIDE = 256

AI_GENERATORS = [
    "midjourney", "dall-e", "dall·e", "dalle", "openai", "chatgpt", "sora", "gpt-image",
    "stable diffusion", "stablediffusion", "sdxl", "automatic1111", "comfyui", "fooocus",
    "invokeai", "novelai", "firefly", "leonardo", "ideogram", "flux", "imagen", "gemini",
    "kandinsky", "шедеврум", "shedevrum", "bing image creator", "krea",
    "runway", "grok", "playground ai", "nightcafe", "dreamstudio",
]

PRETTY = {
    "openai": "OpenAI (ChatGPT / DALL·E)", "chatgpt": "OpenAI (ChatGPT)", "gpt-image": "OpenAI (GPT Image)",
    "dall-e": "OpenAI DALL·E", "dall·e": "OpenAI DALL·E", "dalle": "OpenAI DALL·E", "sora": "OpenAI Sora",
    "firefly": "Adobe Firefly", "midjourney": "Midjourney", "gemini": "Google Gemini", "imagen": "Google Imagen",
    "flux": "FLUX", "grok": "xAI Grok", "kandinsky": "Kandinsky", "шедеврум": "Яндекс Шедеврум",
    "shedevrum": "Яндекс Шедеврум", "leonardo": "Leonardo AI", "ideogram": "Ideogram",
}

PNG_AI_KEYS = {
    "parameters": "Stable Diffusion (AUTOMATIC1111 / Forge)",
    "prompt": "ComfyUI",
    "workflow": "ComfyUI",
    "invokeai_metadata": "InvokeAI",
    "dream": "InvokeAI",
    "sd-metadata": "InvokeAI",
    "fooocus_scheme": "Fooocus",
}

SD_PARAMS_RE = re.compile(r"(Steps:\s*\d+.*Sampler:|Negative prompt:|CFG scale:)", re.I | re.S)
IPTC_AI_RE = re.compile(rb"(compositeWithTrainedAlgorithmicMedia|trainedAlgorithmicMedia|algorithmicMedia)")
C2PA_RE = re.compile(rb"c2pa", re.I)


@dataclass
class AIResult:
    signals: List[str] = field(default_factory=list)
    generator: Optional[str] = None
    c2pa: bool = False
    ml_available: bool = False
    ml_probability: Optional[float] = None
    ml_model: Optional[str] = None
    ml_error: Optional[str] = None
    small_image: bool = False

    @property
    def metadata_says_ai(self) -> bool:
        return bool(self.signals)

    def to_dict(self) -> dict:
        return {
            "signals": self.signals,
            "generator": self.generator,
            "c2pa": self.c2pa,
            "ml_available": self.ml_available,
            "ml_probability": self.ml_probability,
            "ml_model": self.ml_model,
            "ml_error": self.ml_error,
            "small_image": self.small_image,
        }


def _find_generator(text: str) -> Optional[str]:
    low = text.lower()
    for g in AI_GENERATORS:
        if re.search(r"(?<![a-zа-я])" + re.escape(g) + r"(?![a-zа-я])", low):
            return PRETTY.get(g, g)
    return None


def check_metadata(data: bytes, exif: Optional[dict] = None) -> AIResult:
    """Ищет следы нейросетей в метаданных и служебных блоках файла."""
    res = AIResult()
    img = Image.open(BytesIO(data))

    info = {str(k).lower(): v for k, v in (img.info or {}).items()}
    for key, gen in PNG_AI_KEYS.items():
        if key in info:
            res.signals.append(f"Служебный блок «{key}» — характерен для {gen}.")
            res.generator = res.generator or gen

    texts = [str(v) for v in info.values() if isinstance(v, (str, bytes))]
    for k in ("Software", "ImageDescription", "UserComment", "Artist", "XPComment", "MakerNote"):
        v = (exif or {}).get(k)
        if v is not None:
            texts.append(v.decode("utf-8", "ignore") if isinstance(v, bytes) else str(v))

    for t in texts:
        if SD_PARAMS_RE.search(t):
            res.signals.append("Найдены параметры генерации (prompt, Steps, Sampler, CFG scale).")
            res.generator = res.generator or "Stable Diffusion"
            break

    software = str((exif or {}).get("Software", "")) + " " + str(info.get("software", ""))
    gen = _find_generator(software)
    if gen:
        res.signals.append(f"В поле Software указан генератор: «{software.strip()}».")
        res.generator = res.generator or gen

    m = IPTC_AI_RE.search(data)
    if m:
        res.signals.append(
            f"Метка IPTC DigitalSourceType «{m.group(1).decode()}» — файл помечен как созданный ИИ."
        )

    m = C2PA_RE.search(data)
    if m:
        res.c2pa = True
        window = data[m.start(): m.start() + 200_000].decode("latin-1", "ignore")
        gen = _find_generator(window)
        if gen:
            res.signals.append(f"Content Credentials (C2PA) упоминают генератор «{gen}».")
            res.generator = res.generator or gen

    seen = set()
    res.signals = [s for s in res.signals if not (s in seen or seen.add(s))]
    return res


def ml_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


@lru_cache(maxsize=2)
def _pipeline(model: str):
    from transformers import pipeline
    return pipeline("image-classification", model=model)


def ml_probability(data: bytes, model: str = DEFAULT_MODEL) -> float:
    """Вероятность (0..1), что изображение сгенерировано ИИ, по мнению модели."""
    img = Image.open(BytesIO(data)).convert("RGB")
    out = _pipeline(model)(img, top_k=None)
    ai_words = ("artificial", "ai", "fake", "generated", "synthetic")
    for row in out:
        if any(w == row["label"].lower() or w in row["label"].lower().split("_") for w in ai_words):
            return float(row["score"])
    real = next((r for r in out if r["label"].lower() in ("real", "human", "natural")), None)
    if real is not None:
        return 1.0 - float(real["score"])
    raise ValueError(f"Неизвестные метки модели: {[r['label'] for r in out]}")


def detect(data: bytes, exif: Optional[dict] = None, use_ml: bool = False,
           model: str = DEFAULT_MODEL) -> AIResult:
    res = check_metadata(data, exif)
    res.ml_available = ml_available()
    w, h = Image.open(BytesIO(data)).size
    res.small_image = min(w, h) < MIN_SIDE
    if use_ml and res.ml_available:
        res.ml_model = model
        try:
            res.ml_probability = round(ml_probability(data, model), 4)
        except Exception as e:
            res.ml_error = str(e)
    return res
