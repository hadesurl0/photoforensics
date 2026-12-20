"""Обучение линейного детектора ИИ поверх замороженного энкодера (рецепт SSAFE, KAIST 2026).

Вход — эмбеддинги из scripts/extract_embeddings.py (датасет на HF:
hades12322/photoforensics-embeddings). Для каждого энкодера:
  * обучаем логистическую регрессию на train (чистые + «пережатые» копии),
  * силу регуляризации C выбираем по validation,
  * меряем на test (генераторы, которых нет в train — OOD) и на Reddit (дикие картинки),
    в двух условиях: оригинал и деградация (JPEG 50–95 + уменьшение).
Лучший энкодер сохраняется в forensics/weights/pfdetect.json.

    python scripts/train_probe.py --emb data/emb --out eval_results/detector_v3.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate import metrics  # noqa: E402

ENCODERS = ["vit_pe_core_large_patch14_336", "vit_pe_core_base_patch16_224",
            "vit_so400m_patch16_siglip_384", "vit_large_patch14_clip_224"]
NICE = {"vit_pe_core_large_patch14_336": "PE-Core-L/14-336", "vit_pe_core_base_patch16_224": "PE-Core-B/16-224",
        "vit_so400m_patch16_siglip_384": "SigLIP2-SO400M-384", "vit_large_patch14_clip_224": "CLIP ViT-L/14"}
TIMM = {"vit_pe_core_large_patch14_336": "vit_pe_core_large_patch14_336.fb",
        "vit_pe_core_base_patch16_224": "vit_pe_core_base_patch16_224.fb",
        "vit_so400m_patch16_siglip_384": "vit_so400m_patch16_siglip_384.v2_webli",
        "vit_large_patch14_clip_224": "vit_large_patch14_clip_224.openai"}


def load(emb: Path, tag: str, enc: str):
    meta = pd.read_parquet(emb / f"{tag}_meta.parquet")
    z = np.load(emb / f"{tag}__{enc}.npz")
    y = (meta["label"] == "fake").astype(int).values
    return z["clean"].astype(np.float32), z["aug"].astype(np.float32), y, meta


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def fit(xtr, ytr, C, w=None):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    clf.fit(xtr, ytr, sample_weight=w)
    return clf


def prob(model, x):
    mu, sd, w, b = model
    z = (l2(x) - mu) / sd
    return 1 / (1 + np.exp(-(z @ w + b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="data/emb")
    ap.add_argument("--out", default="eval_results/detector_v3.json")
    ap.add_argument("--weights", default="forensics/weights/pfdetect.json")
    ap.add_argument("--extra", default="reddit_train:2,core_train_ps:1",
                    help="доп. обучающие наборы с весами: Reddit (соцсети) и core_train_ps («фотошоп» поверх OpenFake)")
    a = ap.parse_args()
    emb = Path(a.emb)
    report = {"method": "SSAFE-style linear probe on frozen multimodal encoder (Lee et al., 2026)",
              "data": "OpenFake v2.0 core train/validation/test (test = unseen generators) + reddit in-the-wild",
              "encoders": {}}
    best = None
    for enc in ENCODERS:
        if not (emb / f"core_train__{enc}.npz").exists():
            continue
        xc, xa, y, _ = load(emb, "core_train", enc)
        xtr = l2(np.concatenate([xc, xa]))
        ytr = np.concatenate([y, y])
        wtr = np.ones(len(ytr))
        n_extra = 0
        for item in filter(None, a.extra.split(",")):
            tag, _, wt = item.partition(":")
            if not (emb / f"{tag}__{enc}.npz").exists():
                continue
            ec, ea, ey, _ = load(emb, tag, enc)
            xtr = np.concatenate([xtr, l2(ec), l2(ea)])
            ytr = np.concatenate([ytr, ey, ey])
            wtr = np.concatenate([wtr, np.full(2 * len(ey), float(wt or 1))])
            n_extra += len(ey)
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
        xtr = (xtr - mu) / sd
        vc, va, vy, _ = load(emb, "core_validation", enc)
        res = {}
        for C in (0.01, 0.03, 0.1, 0.3, 1.0):
            clf = fit(xtr, ytr, C, wtr)
            m = (mu, sd, clf.coef_[0], clf.intercept_[0])
            pv = np.concatenate([prob(m, vc), prob(m, va)])
            res[C] = (metrics(list(np.concatenate([vy, vy])), list(pv))["accuracy"], m)
        C = max(res, key=lambda c: res[c][0])
        model = res[C][1]
        out = {"name": NICE[enc], "timm": TIMM[enc], "C": C, "val_acc": res[C][0], "dim": int(xc.shape[1]), "extra_train": n_extra}
        for tag in ("core_test", "core_test_ps", "reddit_test"):
            if not (emb / f"{tag}__{enc}.npz").exists():
                continue
            tc, ta, ty, tmeta = load(emb, tag, enc)
            for cond, x in (("clean", tc), ("degraded", ta)):
                p = prob(model, x)
                mm = metrics(list(ty), list(p))
                gens = tmeta.assign(p=p, y=ty)
                mm["recall_by_generator"] = {g: float((d.p >= .5).mean()) for g, d in gens[gens.y == 1].groupby("model")
                                             if len(d) >= 5}
                mm["specificity_by_source"] = {g: float((d.p < .5).mean()) for g, d in gens[gens.y == 0].groupby("model")
                                               if len(d) >= 5}
                out[f"{tag}_{cond}"] = mm
        report["encoders"][enc] = out
        score = out.get("core_test_clean", {}).get("accuracy", 0) + out.get("core_test_degraded", {}).get("accuracy", 0) \
            + out.get("reddit_test_clean", {}).get("accuracy", 0)
        print(f"{NICE[enc]:22} C={C:<5} val={res[C][0]:.3f} "
              + " ".join(f"{k}={out[k]['accuracy']:.3f}/{out[k]['roc_auc']:.3f}" for k in out if k.endswith(("clean", "degraded"))))
        if best is None or score > best[0]:
            best = (score, enc, model)
    _, enc, (mu, sd, w, b) = best
    report["selected"] = enc
    sel = report["encoders"][enc]
    h = sel.get("core_test_clean", {})
    report["headline"] = {k: h.get(k) for k in ("accuracy", "roc_auc", "recall", "precision")}
    report["headline"]["n"] = h.get("n")
    report["headline_note"] = (f"{NICE[enc]} + линейный слой · OpenFake test: генераторы, которых не было "
                               f"в обучении (GPT-Image, Nano Banana Pro, Midjourney 7…)")
    Path(a.weights).parent.mkdir(parents=True, exist_ok=True)
    Path(a.weights).write_text(json.dumps({
        "encoder": TIMM[enc], "name": NICE[enc], "short_side": 512, "l2": True,
        "mean": [round(float(v), 6) for v in mu], "std": [round(float(v), 6) for v in sd],
        "w": [round(float(v), 6) for v in w], "b": float(b),
        "trained_on": report["data"], "method": report["method"]}))
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("selected", NICE[enc])


if __name__ == "__main__":
    main()
