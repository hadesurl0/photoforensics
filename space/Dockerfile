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
ARG CACHEBUST=7
RUN echo "build $CACHEBUST" && git clone --depth 1 $REPO . \
    && pip install --no-cache-dir --user -r requirements-ml.txt \
    && python -c "import timm, torch, cv2, c2pa, reportlab, fastapi; print('deps ok')"

# Энкодер PF-Detect и списки доверия C2PA скачиваем при сборке (старые B-Free/SwinV2 — только по запросу)
RUN timeout 900 python -c "from forensics import provenance as p, pfdetect as f; f._encoder(); \
[p._pem(n) for n in p.TRUST_URLS]; print('weights ok')" ; timeout 300 python scripts/make_samples.py ; true

EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
