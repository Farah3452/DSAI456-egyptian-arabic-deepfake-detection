# syntax=docker/dockerfile:1
# CPU-only evaluation image for "Spotting Cloned Voices" (DSAI 456).
# Default command loads the saved weights and evaluates on the locked test set. No training.
FROM python:3.11.11-slim-bookworm

# The grader runs with a read-only root filesystem: only /tmp (empty tmpfs) and /out are writable,
# so every cache and $HOME points into /tmp. Weights and test data live in /app, never in /tmp.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=1234 \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    HOME=/tmp HF_HOME=/tmp/hf MPLCONFIGDIR=/tmp/mpl XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch NUMBA_CACHE_DIR=/tmp/numba STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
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

# Non-root user; the image's files stay root-owned and read-only to it
RUN useradd --uid 10001 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin runner
USER 10001

EXPOSE 8501
# Default (project kind "batch"): read /data, evaluate, write report + metrics + figures to /out, exit 0.
# Web demo (not graded): docker run --rm -p 8501:8501 <image> voiceguard
CMD ["python", "-m", "dfd.run"]
