"""Криптографическая проверка Content Credentials (C2PA).

Используется официальный SDK Content Authenticity Initiative (c2pa-python →
c2pa-rs), тот же движок, что и у verify.contentauthenticity.org. Проверяется:

* подпись манифеста (COSE) и цепочка сертификата до доверенных корней —
  официальный C2PA Trust List + замороженный интерим-список CAI;
* хэш-привязка манифеста к пикселям (assertion.dataHash) — если файл
  изменили после подписи, будет ``Invalid``;
* штамп времени TSA, история действий (c2pa.actions) и ингредиенты.

Итог как у C2PA-валидатора: Trusted / Valid (подпись цела, но издатель не в
списке доверия) / Invalid (подделка или порча) / нет манифеста.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import os

TRUST_DIR = Path(os.environ.get("PHOTOFORENSICS_CACHE", Path.home() / ".cache" / "photoforensics")) / "trust"
TRUST_URLS = {
    # официальный C2PA Trust List и замороженные интерим-списки CAI (до 01.01.2026)
    "C2PA-TRUST-LIST.pem": "https://raw.githubusercontent.com/c2pa-org/conformance-public/main/trust-list/C2PA-TRUST-LIST.pem",
    "anchors.pem": "https://raw.githubusercontent.com/contentauth/verify-site/main/static/trust/anchors.pem",
    "allowed.pem": "https://raw.githubusercontent.com/contentauth/verify-site/main/static/trust/allowed.pem",
}

ACTIONS_RU = {
    "c2pa.created": "создано",
    "c2pa.opened": "открыто",
    "c2pa.edited": "отредактировано",
    "c2pa.color_adjustments": "цветокоррекция",
    "c2pa.cropped": "кадрирование",
    "c2pa.resized": "изменение размера",
    "c2pa.converted": "конвертация",
    "c2pa.filtered": "фильтр",
    "c2pa.placed": "вставлен фрагмент",
    "c2pa.removed": "удалён фрагмент",
    "c2pa.drawing": "рисование",
    "c2pa.published": "опубликовано",
    "c2pa.transcoded": "перекодировано",
    "c2pa.repackaged": "переупаковано",
    "c2pa.orientation": "поворот",
}
SOURCE_RU = {
    "trainedAlgorithmicMedia": "сгенерировано ИИ",
    "compositeWithTrainedAlgorithmicMedia": "монтаж с ИИ-фрагментами",
    "algorithmicMedia": "алгоритмическая генерация",
    "digitalCapture": "снято камерой",
    "compositeCapture": "склейка снимков",
    "digitalArt": "цифровой рисунок",
    "composite": "монтаж",
}
STATUS_RU = {
    "signingCredential.untrusted": "сертификат подписанта не из списка доверия",
    "signingCredential.expired": "сертификат истёк",
    "signingCredential.revoked": "сертификат отозван",
    "claimSignature.mismatch": "подпись не совпадает — манифест подделан",
    "assertion.dataHash.mismatch": "пиксели изменены после подписи",
    "assertion.hashedURI.mismatch": "утверждение изменено после подписи",
    "timeStamp.mismatch": "штамп времени не совпадает",
    "timeStamp.untrusted": "служба времени не из списка доверия",
}


@dataclass
class Action:
    action: str
    label: str
    when: Optional[str] = None
    agent: Optional[str] = None
    source: Optional[str] = None


@dataclass
class Provenance:
    available: bool                      # установлен ли SDK
    present: bool = False                # найден ли манифест
    state: Optional[str] = None          # Trusted / Valid / Invalid
    signer: Optional[str] = None
    issuer: Optional[str] = None
    signed_at: Optional[str] = None
    alg: Optional[str] = None
    generator: Optional[str] = None
    title: Optional[str] = None
    actions: List[Action] = field(default_factory=list)
    ingredients: List[str] = field(default_factory=list)
    manifests: int = 0
    failures: List[str] = field(default_factory=list)
    ai_source: Optional[str] = None
    error: Optional[str] = None

    @property
    def verdict(self) -> str:
        if not self.available:
            return "SDK C2PA не установлен (нужен Python 3.10+ и пакет c2pa-python)"
        if not self.present:
            return "Content Credentials не найдены"
        if self.state == "Trusted":
            return "Подпись верна, издатель в списке доверия C2PA"
        if self.state == "Valid":
            return "Подпись верна, но издатель не в списке доверия"
        return "Манифест повреждён или подделан"

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "actions"}
        d["actions"] = [a.__dict__ for a in self.actions]
        d["verdict"] = self.verdict
        return d


def sdk_available() -> bool:
    try:
        import c2pa  # noqa: F401
        return True
    except Exception:
        return False


def _pem(name: str) -> str:
    p = TRUST_DIR / name
    if not p.exists():
        try:
            import urllib.request
            TRUST_DIR.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(TRUST_URLS[name], timeout=20) as r:
                p.write_bytes(r.read())
        except Exception:
            return ""
    return "".join(re.findall(r"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----\n?",
                              p.read_text(), re.S))


@lru_cache(maxsize=1)
def _settings():
    import c2pa
    anchors = _pem("C2PA-TRUST-LIST.pem") + _pem("anchors.pem")
    cfg = {"verify": {"verify_cert_anchors": True},
           "trust": {"trust_anchors": anchors, "allowed_list": _pem("allowed.pem")}}
    return c2pa.Settings.from_dict(cfg)


def _mime(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1"):
        return "image/heic"
    if data[4:12] == b"ftypavif":
        return "image/avif"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    return "image/jpeg"


def _short(name: Optional[str]) -> Optional[str]:
    return name.split("/")[-1] if name else name


def verify(data: bytes) -> Provenance:
    if not sdk_available():
        return Provenance(available=False)
    import c2pa
    res = Provenance(available=True)
    try:
        with c2pa.Context(_settings()) as ctx:
            with c2pa.Reader(_mime(data), io.BytesIO(data), context=ctx) as reader:
                store = json.loads(reader.json())
    except Exception as exc:
        name = type(exc).__name__
        if "NotFound" in name or "no JUMBF" in str(exc):
            return res
        res.present = b"c2pa" in data[:400_000]
        res.state = "Invalid" if res.present else None
        res.error = f"{name}: {exc}"[:200]
        return res

    res.present = True
    res.state = store.get("validation_state")
    res.manifests = len(store.get("manifests", {}))
    active = store["manifests"].get(store.get("active_manifest"), {})
    sig = active.get("signature_info") or {}
    res.signer, res.issuer = sig.get("common_name"), sig.get("issuer")
    res.signed_at, res.alg = sig.get("time"), sig.get("alg")
    info = active.get("claim_generator_info") or []
    if info:
        res.generator = ", ".join(f"{i.get('name', '')} {i.get('version', '')}".strip() for i in info)
    else:
        res.generator = active.get("claim_generator")
    res.title = active.get("title")
    for ing in active.get("ingredients", []):
        res.ingredients.append(f"{ing.get('title', '?')} ({ing.get('relationship', '')})")
    for a in active.get("assertions", []):
        if not a.get("label", "").startswith("c2pa.actions"):
            continue
        for act in a.get("data", {}).get("actions", []):
            code = act.get("action", "")
            agent = act.get("softwareAgent")
            if isinstance(agent, dict):
                agent = agent.get("name")
            src = _short(act.get("digitalSourceType"))
            res.actions.append(Action(code, ACTIONS_RU.get(code, code), act.get("when"), agent, src))
            if src and "lgorithmic" in src:
                res.ai_source = SOURCE_RU.get(src, src)
    for st in store.get("validation_status", []) or []:
        code = st.get("code", "")
        res.failures.append(f"{code} — {STATUS_RU.get(code, st.get('explanation', ''))}")
    return res
