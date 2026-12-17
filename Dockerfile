# syntax=docker/dockerfile:1
# CPU-only evaluation image for "Spotting Cloned Voices" (DSAI 456).
# Default command loads the saved weights and evaluates on the locked test set. No training.
FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=1234 \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLCONFIGDIR=/tmp/mpl \
    PYTHONPATH=/app/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# soundfile's manylinux wheel bundles libsndfile, so no apt packages are needed
WORKDIR /app
# (optional build secret "ca" = extra CA bundle, only for builds behind a TLS-inspecting proxy; not stored in the image)
RUN --mount=type=secret,id=ca,required=false \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchaudio==2.6.0
COPY requirements.txt .
RUN --mount=type=secret,id=ca,required=false \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; \
    pip install --no-cache-dir -r requirements.txt

COPY README.md THIRD_PARTY_LICENSES.md ./
COPY configs/ configs/
COPY src/ src/
COPY app/ app/
RUN install -m 755 app/voiceguard /usr/local/bin/voiceguard
COPY scripts/ scripts/
COPY weights/ weights/
COPY data/test/ data/test/
COPY data/manifest.csv data/manifest.csv

EXPOSE 8501
# Default: evaluation. Web demo: docker run --rm -p 8501:8501 <image> voiceguard
CMD ["python", "-m", "dfd.evaluate"]
