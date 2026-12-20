FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git fonts-dejavu-core libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    PHOTOFORENSICS_CACHE=/home/user/.cache/photoforensics \
    HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=2
WORKDIR /home/user/app

RUN pip install --no-cache-dir --user torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user "pillow>=11" pandas numpy opencv-python-headless reportlab c2pa-python \
       timm safetensors huggingface_hub transformers fastapi uvicorn python-multipart

# Код берём прямо из GitHub — Space пересобирается правкой CACHEBUST
ARG REPO=https://github.com/hadesurl0/photoforensics
ARG CACHEBUST=5
RUN echo "build $CACHEBUST" && git clone --depth 1 $REPO . \
    && pip install --no-cache-dir --user -r requirements-ml.txt \
    && python -c "import timm, torch, cv2, c2pa, reportlab, fastapi; print('deps ok')"

# Веса моделей (наш PF-Detect + энкодер, B-Free, SwinV2), списки доверия C2PA и примеры — при сборке
RUN python -c "from forensics import detectors as d, provenance as p, pfdetect as f; \
f.available() and f._encoder(); d._bfree_weights(); d._swin_pipe(); \
[p._pem(n) for n in p.TRUST_URLS]; print('weights ok')" ; python scripts/make_samples.py

EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
