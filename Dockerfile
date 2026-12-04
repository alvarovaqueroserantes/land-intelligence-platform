# Hardened multi-stage image (D-053): non-root, slim runtime, Python 3.13
# (matches CI), parameterized geography (no hardcoded city).
# syntax=docker/dockerfile:1

# ── builder ───────────────────────────────────────────────────────────────────
FROM python:3.13-slim AS builder
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /app/requirements.txt
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip setuptools wheel \
    && /opt/venv/bin/pip install -r /app/requirements.txt

# ── runtime ───────────────────────────────────────────────────────────────────
FROM python:3.13-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    REOS_ENV=production \
    REOS_PIPELINE_CITY="Region A Example Town"
# Non-root user (D-053).
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY . /app
RUN chown -R appuser:appuser /app
USER appuser

# Default entrypoint runs the batch pipeline; the city is parameterized via the
# REOS_PIPELINE_CITY env var so one image serves any geography.
#   docker run -e REOS_PIPELINE_CITY="..." <image>
# To serve the API instead, override:
#   docker run --entrypoint uvicorn <image> src.api.app:app --host 0.0.0.0 --port 8000
# (the API variant adds a HEALTHCHECK on /health at the deployment layer).
ENTRYPOINT ["sh", "-c", "exec python -m src.pipeline_orchestrator --city \"$REOS_PIPELINE_CITY\" --storage-mode versioned"]
