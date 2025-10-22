# ---------- Base ----------
FROM python:3.12-slim

# System deps for OpenCV, Ultralytics, pandas/xlsx
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ---------- Env ----------
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UVICORN_HOST=0.0.0.0 \
    UVICORN_PORT=8000 \
    UVICORN_WORKERS=1

# ---------- Workdir ----------
WORKDIR /app

# ---------- Requirements first (good caching) ----------
COPY requirements.txt ./
RUN python -m pip install -U pip && pip install -r requirements.txt

# ---------- App ----------
COPY . .

# Make sure results dir exists even if repo is clean
RUN mkdir -p static/results

# ---------- Healthcheck (FastAPI /health) ----------
HEALTHCHECK --interval=30s --timeout=3s --retries=5 CMD \
  wget -qO- http://127.0.0.1:${UVICORN_PORT}/health || exit 1

# ---------- Expose ----------
EXPOSE 8000

# ---------- Run ----------
# Use --env-file .env at runtime to override secrets and ports
CMD ["sh", "-c", "uvicorn main:app --host $UVICORN_HOST --port $UVICORN_PORT --workers $UVICORN_WORKERS"]
