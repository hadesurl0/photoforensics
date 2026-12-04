"""Проверка пиксельных методов на синтетических подделках.

Берём настоящие фото из набора (manifest.csv, label=0), делаем три версии:
чистая (JPEG 92 → 90), склейка (вставка чужого фрагмента, ранее сжатого
JPEG 55, 1/16 площади) и copy-move (копия фрагмента 1/16 площади внутри кадра).
Считаем долю срабатываний каждого метода.

    python scripts/eval_pixels.py data/evalset --n 49
"""
import argparse
import csv
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image  # noqa: E402

from forensics import pixels as P  # noqa: E402

PHOTO_SOURCES = ("coco", "food101", "furniture", "imagenet", "portraits", "stanford_cars")


def jpg(im, q):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return b.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--n", type=int, default=49)
    ap.add_argument("--out", default="eval_results/pixels.json")
    a = ap.parse_args()
    root = Path(a.folder)
    rows = [r for r in csv.DictReader(open(root / "manifest.csv"))
            if r["label"] == "0" and r.get("source", "") in PHOTO_SOURCES][: a.n]
    stats = {k: {"n": 0, "ela": 0, "copymove": 0} for k in ("clean", "splice", "copymove")}
    for i, r in enumerate(rows):
        im = Image.open(root / r["path"]).convert("RGB")
        base = Image.open(io.BytesIO(jpg(im, 92))).convert("RGB")
        donor = Image.open(root / rows[(i + 7) % len(rows)]["path"]).convert("RGB")
        donor = Image.open(io.BytesIO(jpg(donor, 55))).convert("RGB")
        w, h = base.size
        pw, ph = w // 4, h // 4
        sp = base.copy()
        sp.paste(donor.resize((pw, ph)), (w // 2, h // 3))
        cm = base.copy()
        cm.paste(base.crop((w // 8, h // 8, w // 8 + pw, h // 8 + ph)), (w // 2, h // 2))
        for k, x in (("clean", base), ("splice", sp), ("copymove", cm)):
            rep = P.analyze(jpg(x, 90))
            st = stats[k]
            st["n"] += 1
            st["ela"] += rep.ela_suspicious
            st["copymove"] += rep.copymove_found
        print(f"[{i + 1}/{len(rows)}]", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    for k, st in stats.items():
        print(f"{k:9} n={st['n']}  ELA-флаг={st['ela']}  copy-move-флаг={st['copymove']}")


if __name__ == "__main__":
    main()
