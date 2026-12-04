"""Распознавание фото, сгенерированных нейросетями.

Два независимых способа:
1. Метаданные — следы генераторов (PNG-параметры Stable Diffusion/ComfyUI,
   метка IPTC «trainedAlgorithmicMedia», Content Credentials / C2PA, Software).
   Надёжно, если следы есть, но их легко удалить.
2. Ансамбль нейросетей-детекторов из статей CVPR 2025 (Community Forensics,
   B-Free) — оценивает вероятность генерации по самим пикселям (см. detectors.py).
   Это вероятность, а не доказательство.
"""

import re
from dataclasses import dataclass, field
from io import BytesIO
from typing import Dict, List, Optional

from PIL import Image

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
    ml_scores: Dict[str, float] = field(default_factory=dict)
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
            "ml_scores": self.ml_scores,
            "ml_names": {k: v for k, v in _names().items() if k in self.ml_scores},
            "ml_scale": scale_label(self.ml_probability) if self.ml_probability is not None else None,
            "small_image": self.small_image,
        }


def _names() -> Dict[str, str]:
    from .detectors import INFO
    return {k: v.name for k, v in INFO.items()}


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
    from . import detectors
    return detectors.deps_available()


# Словесная шкала силы признака (по образцу ENFSI Guideline for Evaluative Reporting)
SCALE = [
    (0.97, "очень сильная поддержка версии «ИИ»"),
    (0.85, "сильная поддержка версии «ИИ»"),
    (0.65, "умеренная поддержка версии «ИИ»"),
    (0.35, "результат неопределённый"),
    (0.15, "умеренная поддержка версии «настоящее фото»"),
    (0.0, "сильная поддержка версии «настоящее фото»"),
]


def scale_label(p: float) -> str:
    for thr, label in SCALE:
        if p >= thr:
            return label
    return SCALE[-1][1]


def detect(data: bytes, exif: Optional[dict] = None, use_ml: bool = False,
           models: Optional[tuple] = None) -> AIResult:
    res = check_metadata(data, exif)
    res.ml_available = ml_available()
    w, h = Image.open(BytesIO(data)).size
    res.small_image = min(w, h) < MIN_SIDE
    if use_ml and res.ml_available:
        from . import detectors
        keys = tuple(models or detectors.DEFAULT_ENSEMBLE)
        res.ml_model = " + ".join(detectors.INFO[k].name for k in keys if k in detectors.INFO)
        try:
            out = detectors.run(detectors.load_image(data), keys)
            res.ml_scores = {k: round(v, 4) for k, v in out.scores.items()}
            if out.probability is not None:
                res.ml_probability = round(out.probability, 4)
            if out.errors:
                res.ml_error = "; ".join(f"{detectors.INFO[k].name}: {e}" for k, e in out.errors.items())
        except Exception as e:
            res.ml_error = str(e)
    return res
