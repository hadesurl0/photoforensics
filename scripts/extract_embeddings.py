# /// script
# dependencies = ["torch", "timm>=1.0.15", "pillow", "numpy", "huggingface_hub", "pandas", "pyarrow"]
# ///
"""Эмбеддинги замороженных энкодеров для обучения PF-Detect (рецепт SSAFE, KAIST 2026).

Читаем OpenFake v2 напрямую из parquet (случайные row-группы из многих файлов — так
выборка покрывает больше генераторов), для каждой картинки считаем эмбеддинг «как есть»
и после деградации (JPEG 50–95 + уменьшение 0.5–1.0, как в мессенджерах).
Запускалось на Hugging Face Jobs (GPU L4):  hf jobs uv run --flavor l4x1 scripts/extract_embeddings.py
"""
import io
import os
import random
import threading
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import timm
import torch
from huggingface_hub import HfApi, HfFileSystem
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

DS = "datasets/ComplexDataLab/OpenFake"
ENCODERS = os.environ.get("ENCODERS", "vit_pe_core_large_patch14_336.fb,vit_pe_core_base_patch16_224.fb,"
                          "vit_so400m_patch16_siglip_384.v2_webli,vit_large_patch14_clip_224.openai").split(",")
PLAN = [  # (тег, префикс файлов, сколько картинок, сколько файлов брать)
    ("core_train", "core/train-", int(os.environ.get("N_TRAIN", 14000)), int(os.environ.get("TRAIN_FILES", 60))),
    ("core_validation", "core/validation-", int(os.environ.get("N_VAL", 2000)), 15),
    ("core_test", "core/test-", int(os.environ.get("N_TEST", 4000)), 13),
    (os.environ.get("REDDIT_TAG", "reddit_test"), "reddit/test-", int(os.environ.get("N_REDDIT", 2000)), 5),
]
# строки, которые нельзя брать (например, наш тест), — parquet с колонкой row_id по ссылке
EXCLUDE_URL = os.environ.get("EXCLUDE_URL")
REPO = os.environ.get("OUT_REPO", "hades12322/photoforensics-embeddings")
SHORT, BATCH = 512, 64
DEV = "cuda" if torch.cuda.is_available() else "cpu"
fs = HfFileSystem()
api = HfApi()


def canon(img):
    if img.mode != "RGB":
        img = img.convert("RGB")
    s = min(img.size)
    if s > SHORT:
        k = SHORT / s
        img = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.BICUBIC,
                         reducing_gap=3.0)
    return img


def degrade(img, rng):
    k = rng.uniform(0.5, 1.0)
    if k < 0.97:
        img = img.resize((max(32, round(img.width * k)), max(32, round(img.height * k))), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(50, 95))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


PS_AUG = os.environ.get("PS_AUG") == "1"  # «фотошоп» поверх каждой картинки, метка не меняется


def _photoshop():
    try:
        from photoshop_aug import photoshop
    except ImportError:  # на HF Jobs модуль лежит рядом в датасете
        import importlib.util
        from huggingface_hub import hf_hub_download
        spec = importlib.util.spec_from_file_location(
            "photoshop_aug", hf_hub_download(REPO, "photoshop_aug.py", repo_type="dataset"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        photoshop = mod.photoshop
    return photoshop


def decode(args):
    raw, seed = args
    try:
        im = Image.open(io.BytesIO(raw))
        if im.format == "JPEG":
            im.draft("RGB", (SHORT * 2, SHORT * 2))
        im = canon(im)
        if PS_AUG:
            im = canon(_photoshop()(im, seed)[0])
        au = degrade(im, random.Random(seed))
        out = []
        for x in (im, au):
            b = io.BytesIO()
            x.save(b, "PNG", compress_level=1)
            out.append(b.getvalue())
        return out
    except Exception:
        return None


def heartbeat(msg):
    print(msg, flush=True)
    try:
        api.upload_file(path_or_fileobj=msg.encode(), path_in_repo="STATUS.txt", repo_id=REPO, repo_type="dataset",
                        commit_message="status")
    except Exception as e:
        print("hb fail", e, flush=True)


def read_rg(task):
    path, rg = task
    with fs.open(path) as f:
        t = pq.ParquetFile(f).read_row_group(rg, columns=["image", "label", "model", "type", "row_id"])
    rows = t.to_pylist()
    return [r for r in rows if r.get("image") and r["image"].get("bytes")]


def main():
    t0 = time.time()
    heartbeat(f"start device={DEV} cpus={os.cpu_count()}")
    models, tfs = {}, {}
    for name in ENCODERS:
        m = timm.create_model(name, pretrained=True, num_classes=0).eval().to(DEV)
        if DEV == "cuda":
            m = m.half()
        cfg = timm.data.resolve_data_config({}, model=m)
        models[name], tfs[name] = m, timm.data.create_transform(**cfg)
    heartbeat(f"encoders loaded {time.time() - t0:.0f}s")
    files_all = [x["name"] for x in fs.ls(DS + "/core", detail=True)] + [x["name"] for x in fs.ls(DS + "/reddit", detail=True)]
    pool = ProcessPoolExecutor(max(2, (os.cpu_count() or 4) - 1))
    io_pool = ThreadPoolExecutor(6)
    rng = random.Random(int(os.environ.get("SEED", 0)))
    exclude = set()
    if EXCLUDE_URL:
        exclude = set(pd.read_parquet(EXCLUDE_URL)["row_id"])
        heartbeat(f"exclude {len(exclude)} row_ids")

    for tag, prefix, n, nfiles in PLAN:
        if n <= 0:
            continue
        tag = tag + os.environ.get("TAG_SUFFIX", "")
        files = sorted(f for f in files_all if f.split(DS + "/")[1].startswith(prefix))
        rng.shuffle(files)
        files = files[:nfiles]
        tasks = []
        for f, k in zip(files, io_pool.map(lambda f: pq.ParquetFile(fs.open(f)).metadata.num_row_groups, files)):
            tasks += [(f, i) for i in range(k)]
        rng.shuffle(tasks)
        meta, feats = [], {e: {"clean": [], "aug": []} for e in ENCODERS}
        last = 0
        def prefetch(tasks, window=6):
            futs = [io_pool.submit(read_rg, t) for t in tasks[:window]]
            i = window
            while futs:
                f = futs.pop(0)
                if i < len(tasks):
                    futs.append(io_pool.submit(read_rg, tasks[i]))
                    i += 1
                try:
                    yield f.result()
                except Exception as e:
                    print("rg fail", e, flush=True)

        for rows in prefetch(tasks):
            rows = [r for r in rows if r.get("row_id") not in exclude]
            for s in range(0, len(rows), BATCH):
                batch = rows[s:s + BATCH]
                outs = list(pool.map(decode, [(b["image"]["bytes"], zlib.crc32(str(b.get("row_id")).encode())) for b in batch]))
                keep = [(b, o) for b, o in zip(batch, outs) if o is not None]
                clean = [Image.open(io.BytesIO(o[0])).convert("RGB") for _, o in keep]
                aug = [Image.open(io.BytesIO(o[1])).convert("RGB") for _, o in keep]
                for e in ENCODERS:
                    for kind, imgs in (("clean", clean), ("aug", aug)):
                        x = torch.stack([tfs[e](im) for im in imgs]).to(DEV)
                        if DEV == "cuda":
                            x = x.half()
                        with torch.no_grad():
                            feats[e][kind].append(models[e](x).float().cpu().numpy().astype(np.float16))
                meta += [{"label": b["label"], "model": b["model"], "type": b.get("type"), "row_id": b.get("row_id")}
                         for b, _ in keep]
            if len(meta) - last >= 1000:
                last = len(meta)
                heartbeat(f"{tag} {len(meta)}/{n} {time.time() - t0:.0f}s")
            if len(meta) >= n:
                break
        os.makedirs("out", exist_ok=True)
        for f in os.listdir("out"):
            os.remove(os.path.join("out", f))
        pd.DataFrame(meta).to_parquet(f"out/{tag}_meta.parquet")
        for e in ENCODERS:
            np.savez_compressed(f"out/{tag}__{e.split('.')[0]}.npz", clean=np.concatenate(feats[e]["clean"]),
                                aug=np.concatenate(feats[e]["aug"]))
        api.upload_folder(folder_path="out", repo_id=REPO, repo_type="dataset", commit_message=f"embeddings {tag}")
        heartbeat(f"done {tag} {len(meta)} {time.time() - t0:.0f}s")
    heartbeat(f"ALL DONE {time.time() - t0:.0f}s")
    os._exit(0)


if __name__ == "__main__":
    main()
