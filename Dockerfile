# Web demo image. Kind: web. Starts a web server on port 8000 (0.0.0.0), no arguments, no login.
# Built to the course submission rules: CPU only, read-only root filesystem, non-root user, input from /data
# (may be empty), no training at run time. The batch evaluation is still in the image:
#   docker run --rm --entrypoint python <image> /app/src/run.py --data /data --out /out
FROM python:3.11-slim

WORKDIR /app

# Slow or flaky networks: generous pip timeouts, and the big torch wheel in its own cached layer so a
# failure in the smaller packages afterwards does not download it again. Build-time only (ARG).
ARG PIP_DEFAULT_TIMEOUT=300
ARG PIP_RETRIES=15
COPY requirements-docker.txt .
RUN pip install --no-cache-dir --no-deps "torch==2.11.0+cpu" \
        --extra-index-url https://download.pytorch.org/whl/cpu
# Everything pinned in requirements-docker.txt (torch is already satisfied by the layer above).
RUN pip install --no-cache-dir -r requirements-docker.txt \
        --extra-index-url https://download.pytorch.org/whl/cpu

# Code, trained weights and the baked-in study-area data all live under /app (never under /tmp).
COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY tests/ /app/tests/
COPY models/ /app/models/
COPY assets/ /app/assets/
COPY docs/ /app/docs/
COPY README.md RL-project.geojson /app/

# The root filesystem is read-only at run time: send every cache to /tmp.
ENV HOME=/tmp \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch \
    NUMBA_CACHE_DIR=/tmp/numba \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4

# Run the two U-Nets once, now, and keep their predictions in the image (36 MB), so the demo is ready
# a few seconds after the container starts instead of after about a minute of CPU work.
RUN python /app/src/web_app.py --build-cache && test -s /app/cache/demo_cache.npz

RUN useradd -m -u 10001 runner
USER runner

ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request as u; u.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT','8000'), timeout=4)"

ENTRYPOINT ["python", "/app/src/web_app.py"]
