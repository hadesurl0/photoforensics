"""Замер точности детекторов ИИ на размеченном наборе.

Протокол взят из статей по оценке детекторов (AIGIBench, B-Free, RealHD):
* порог 0.5, accuracy + balanced accuracy (среднее точностей по классам),
  precision / recall / F1 для класса «ИИ», ROC-AUC и AP (не зависят от порога);
* проверка устойчивости: те же картинки, пережатые в JPEG Q=75
  (так их «портят» мессенджеры и соцсети).

Набор: папка с manifest.csv (колонки path,label[,generator,source]),
label = 1 для ИИ, 0 для настоящих.

    python scripts/evaluate.py data/evalset --detectors commfor,bfree,swinv2 --jpeg 75
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from forensics import detectors as D  # noqa: E402


def metrics(y, p, thr=0.5):
    tp = sum(1 for a, b in zip(y, p) if a == 1 and b >= thr)
    tn = sum(1 for a, b in zip(y, p) if a == 0 and b < thr)
    fp = sum(1 for a, b in zip(y, p) if a == 0 and b >= thr)
    fn = sum(1 for a, b in zip(y, p) if a == 1 and b < thr)
    pos, neg = tp + fn, tn + fp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / pos if pos else 0.0
    spec = tn / neg if neg else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    # ROC-AUC через статистику Манна-Уитни
    pos_s = [b for a, b in zip(y, p) if a == 1]
    neg_s = [b for a, b in zip(y, p) if a == 0]
    auc = None
    if pos_s and neg_s:
        wins = sum((ps > ns) + 0.5 * (ps == ns) for ps in pos_s for ns in neg_s)
        auc = wins / (len(pos_s) * len(neg_s))
    # Average precision
    order = sorted(zip(p, y), key=lambda t: -t[0])
    hits, ap = 0, 0.0
    for i, (_, lab) in enumerate(order, 1):
        if lab == 1:
            hits += 1
            ap += hits / i
    ap = ap / pos if pos else None
    return {
        "n": len(y), "accuracy": (tp + tn) / len(y), "balanced_accuracy": (rec + spec) / 2,
        "precision": prec, "recall": rec, "specificity": spec, "f1": f1,
        "roc_auc": auc, "ap": ap, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def jpeg(img, q):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--detectors", default="commfor,bfree,swinv2")
    ap.add_argument("--jpeg", type=int, default=0, help="доп. прогон с JPEG этого качества")
    ap.add_argument("--out", default="eval_results")
    args = ap.parse_args()

    root = Path(args.folder)
    rows = list(csv.DictReader(open(root / "manifest.csv")))
    dets = [d for d in args.detectors.split(",") if d]
    conds = ["original"] + ([f"jpeg{args.jpeg}"] if args.jpeg else [])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scores_path = out / "scores.csv"
    done = set()
    if scores_path.exists():
        done = {(r["path"], r["condition"]) for r in csv.DictReader(open(scores_path))}
    fh = open(scores_path, "a", newline="")
    wr = csv.DictWriter(fh, ["path", "label", "generator", "source", "condition"] + dets)
    if not done:
        wr.writeheader()
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        img = Image.open(root / r["path"]).convert("RGB")
        for cond in conds:
            if (r["path"], cond) in done:
                continue
            im = img if cond == "original" else jpeg(img, args.jpeg)
            rec = {k: r.get(k, "") for k in ("path", "label", "generator", "source")}
            rec["condition"] = cond
            for d in dets:
                rec[d] = f"{D.RUNNERS[d](im):.5f}"
            wr.writerow(rec)
            fh.flush()
        print(f"[{i}/{len(rows)}] {time.time() - t0:.0f}s", flush=True)
    fh.close()
    summarize(scores_path, dets, out)


def summarize(scores_path, dets, out):
    rows = list(csv.DictReader(open(scores_path)))
    report = {}
    for cond in sorted({r["condition"] for r in rows}):
        sub = [r for r in rows if r["condition"] == cond]
        y = [int(r["label"]) for r in sub]
        report[cond] = {}
        import itertools
        combos = [list(c) for k in range(1, len(dets) + 1) for c in itertools.combinations(dets, k)]
        for combo in combos:
            p = [D._sigmoid(sum(float(r[c]) for c in combo) / len(combo)) for r in sub]
            name = "+".join(combo)
            report[cond][name] = metrics(y, p)
            gens = sorted({r["generator"] for r in sub if r["label"] == "1"})
            report[cond][name]["recall_by_generator"] = {
                g: sum(1 for r, pp in zip(sub, p) if r["generator"] == g and pp >= 0.5)
                / max(1, sum(1 for r in sub if r["generator"] == g)) for g in gens}
            srcs = sorted({r["source"] for r in sub if r["label"] == "0"})
            report[cond][name]["specificity_by_source"] = {
                s: sum(1 for r, pp in zip(sub, p) if r["label"] == "0" and r["source"] == s and pp < 0.5)
                / max(1, sum(1 for r in sub if r["label"] == "0" and r["source"] == s)) for s in srcs}
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    for cond, models in report.items():
        print(f"\n== {cond} ==")
        print(f"{'модель':24} {'acc':>6} {'bAcc':>6} {'prec':>6} {'rec':>6} {'F1':>6} {'AUC':>6}")
        for name, m in models.items():
            print(f"{name:24} {m['accuracy']:6.3f} {m['balanced_accuracy']:6.3f} {m['precision']:6.3f} "
                  f"{m['recall']:6.3f} {m['f1']:6.3f} {m['roc_auc'] or 0:6.3f}")
    return report


if __name__ == "__main__":
    main()
