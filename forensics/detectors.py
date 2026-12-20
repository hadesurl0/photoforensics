"""Нейросетевые детекторы ИИ-изображений из научных статей.

Каждый детектор воспроизводит официальную процедуру инференса авторов:

* ``commfor`` — Community Forensics (Park & Owens, CVPR 2025).
  ViT-S/16-384, обучен на 2.7 млн картинок от 4803 генераторов.
  Препроцессинг как в репозитории авторов: Resize(440) → CenterCrop(384) →
  нормализация ImageNet, выход — один логит (sigmoid = вероятность «фейк»).
  Лицензия весов: MIT.
* ``bfree`` — B-Free (Guillaro et al., CVPR 2025, GRIP / Google DeepMind).
  ViT-B/14 + 4 регистра на DINOv2, без ресайза: 5 кропов 504×504
  (центр + 4 угла), логиты усредняются. Лицензия: только некоммерческое
  использование (учебный проект — ок).
* ``swinv2`` — haywoodsloan/ai-image-detector-deploy (SwinV2, Apache-2.0),
  прежний детектор проекта, оставлен как базовая линия.

Ансамбль усредняет логиты включённых моделей (late fusion). По умолчанию
B-Free + SwinV2 — лучшая пара на нашем тесте (eval_results/metrics.json),
особенно после пережатия JPEG Q75.
"""

from __future__ import annotations

import io
import math
import os
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional

CACHE = Path(os.environ.get("PHOTOFORENSICS_CACHE", Path.home() / ".cache" / "photoforensics"))
BFREE_URL = "https://www.grip.unina.it/download/prog/B-Free/weights/BFREE_dino2reg4.zip"
COMMFOR_REPO = "OwensLab/commfor-model-384"
SWINV2_REPO = "haywoodsloan/ai-image-detector-deploy"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class DetectorInfo:
    key: str
    name: str
    paper: str
    venue: str
    arch: str
    license: str
    url: str


INFO: Dict[str, DetectorInfo] = {
    "pfdetect": DetectorInfo(
        "pfdetect", "PF-Detect (наша модель)",
        "Обучена нами по рецепту SSAFE: Lee et al. Simple and Strong AI-Generated Image Detection "
        "via Frozen Vision Encoders (KAIST, 2026) на датасете OpenFake v2",
        "SSAFE 2026 · OpenFake", "PE-Core (Meta) + линейный классификатор", "веса — наши; энкодер Apache-2.0",
        "https://arxiv.org/abs/2606.08634"),
    "commfor": DetectorInfo(
        "commfor", "Community Forensics",
        "Park, Owens. Community Forensics: Using Thousands of Generators to Train Fake Image Detectors",
        "CVPR 2025", "ViT-S/16, вход 384", "MIT",
        "https://arxiv.org/abs/2411.04125"),
    "bfree": DetectorInfo(
        "bfree", "B-Free",
        "Guillaro, Zingarini, Usman, Sud, Cozzolino, Verdoliva. A Bias-Free Training Paradigm "
        "for More General AI-generated Image Detection",
        "CVPR 2025", "ViT-B/14 + DINOv2-reg4, 5 кропов 504", "GRIP, некоммерческая",
        "https://arxiv.org/abs/2412.17671"),
    "swinv2": DetectorInfo(
        "swinv2", "SwinV2", "haywoodsloan/ai-image-detector-deploy",
        "Hugging Face", "SwinV2", "Apache-2.0",
        "https://huggingface.co/haywoodsloan/ai-image-detector-deploy"),
}

_HAS_PF = (Path(__file__).with_name("weights") / "pfdetect.json").exists()
DEFAULT_ENSEMBLE = tuple(
    k.strip() for k in os.environ.get("PHOTOFORENSICS_DETECTORS", "pfdetect" if _HAS_PF else "bfree,swinv2").split(",")
    if k.strip()
)


def deps_available() -> bool:
    try:
        import timm  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(x, 50.0), -50.0)))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _to_tensor(img, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    import numpy as np
    import torch
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    arr = (arr - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0)


# ---------------------------------------------------------------- CommFor
@lru_cache(maxsize=1)
def _commfor_model():
    import timm
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = os.environ.get("PHOTOFORENSICS_COMMFOR_WEIGHTS") or hf_hub_download(COMMFOR_REPO, "model.safetensors")
    vit = timm.create_model("vit_small_patch16_384.augreg_in21k_ft_in1k", pretrained=False, num_classes=1)
    state = {k[len("vit."):]: v for k, v in load_file(path).items() if k.startswith("vit.")}
    vit.load_state_dict(state)
    vit.eval()
    torch.set_grad_enabled(False)
    return vit


def commfor_logit(img) -> float:
    from PIL import Image
    w, h = img.size
    s = 440 / min(w, h)
    img = img.convert("RGB").resize((max(384, round(w * s)), max(384, round(h * s))), Image.BILINEAR)
    w, h = img.size
    left, top = (w - 384) // 2, (h - 384) // 2
    img = img.crop((left, top, left + 384, top + 384))
    return float(_commfor_model()(_to_tensor(img)).reshape(-1)[0])


# ---------------------------------------------------------------- B-Free
def _bfree_weights() -> Path:
    env = os.environ.get("PHOTOFORENSICS_BFREE_WEIGHTS")
    if env:
        return Path(env)
    target = CACHE / "BFREE_dino2reg4" / "model_epoch_best.pth"
    if target.exists():
        return target
    import urllib.request
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = CACHE / "bfree.zip.part"
    urllib.request.urlretrieve(BFREE_URL, tmp)
    with zipfile.ZipFile(tmp) as z:
        z.extractall(CACHE)
    tmp.unlink()
    return target


@lru_cache(maxsize=1)
def _bfree_model():
    import timm
    import torch

    vit = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=False, num_classes=1)
    vit.set_input_size(img_size=504)
    state = torch.load(_bfree_weights(), map_location="cpu", weights_only=True)["model"]
    vit.patch_embed.load_state_dict({k[12:]: v for k, v in state.items() if k.startswith("patch_embed.")})
    pe = vit.patch_embed
    vit.patch_embed = torch.nn.Identity()
    vit.load_state_dict({k: v for k, v in state.items() if not k.startswith("patch_embed.")})
    vit.eval()
    torch.set_grad_enabled(False)
    return vit, pe


def bfree_logit(img) -> float:
    """5 кропов в пространстве патчей, как Wrapper5crops у авторов."""
    import torch

    vit, pe = _bfree_model()
    x = _to_tensor(img)
    gh, gw = pe.grid_size
    emb = pe.proj(x)
    if emb.shape[-2] < gh or emb.shape[-1] < gw:
        rh = max(math.ceil(gh / emb.shape[-2]), 1)
        rw = max(math.ceil(gw / emb.shape[-1]), 1)
        emb = emb.repeat(1, 1, rh, rw)[..., :max(gh, emb.shape[-2]), :max(gw, emb.shape[-1])]
    hs = max((emb.shape[-2] - gh) // 2, 0)
    ws = max((emb.shape[-1] - gw) // 2, 0)
    crops = torch.cat((
        emb[:, :, hs:hs + gh, ws:ws + gw],
        emb[:, :, :gh, :gw],
        emb[:, :, -gh:, :gw],
        emb[:, :, -gh:, -gw:],
        emb[:, :, :gh, -gw:],
    ), 0)
    crops = pe.norm(crops.flatten(2).transpose(1, 2))
    return float(vit(crops).mean())


# ---------------------------------------------------------------- SwinV2
@lru_cache(maxsize=1)
def _swin_pipe():
    from transformers import pipeline
    return pipeline("image-classification", model=SWINV2_REPO, device="cpu")


def swinv2_logit(img) -> float:
    out = _swin_pipe()(img.convert("RGB"), top_k=None)
    fake = None
    for item in out:
        label = str(item["label"]).lower()
        if any(t in label for t in ("artificial", "ai", "fake", "generated", "synthetic")):
            fake = float(item["score"])
    if fake is None:
        real = next((float(i["score"]) for i in out if "real" in str(i["label"]).lower()), 0.5)
        fake = 1 - real
    return _logit(fake)


def pfdetect_logit(img) -> float:
    from . import pfdetect
    return pfdetect.logit(img)


RUNNERS: Dict[str, Callable] = {"pfdetect": pfdetect_logit, "commfor": commfor_logit, "bfree": bfree_logit,
                                "swinv2": swinv2_logit}


@dataclass
class EnsembleResult:
    probability: Optional[float]
    scores: Dict[str, float] = field(default_factory=dict)      # вероятности по моделям
    errors: Dict[str, str] = field(default_factory=dict)

    @property
    def models(self) -> List[str]:
        return list(self.scores)


def run(img, detectors=DEFAULT_ENSEMBLE) -> EnsembleResult:
    """Запускает выбранные детекторы и усредняет логиты."""
    res = EnsembleResult(None)
    logits = []
    for key in detectors:
        try:
            import torch
            with torch.inference_mode():  # grad-режим у torch свой в каждом потоке веб-сервера
                lg = RUNNERS[key](img)
        except Exception as exc:  # одна модель упала — остальные работают
            res.errors[key] = f"{type(exc).__name__}: {exc}"[:200]
            continue
        logits.append(lg)
        res.scores[key] = _sigmoid(lg)
    if logits:
        res.probability = _sigmoid(sum(logits) / len(logits))
    return res


def load_image(data: bytes):
    from PIL import Image, ImageOps
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")
