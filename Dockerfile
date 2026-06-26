# ============================================================================
# QueueStorm Investigator — Production Dockerfile
# ----------------------------------------------------------------------------
# Multi-stage build:
#   1. builder  : install Python deps into a slim virtualenv
#   2. runtime  : copy only the venv + app code (small, non-root, secure)
#
# Build:  docker build -t queuestorm-investigator:latest .
# Run:    docker run --rm -p 8000:8000 --env-file .env queuestorm-investigator:latest
# ============================================================================

# ---------------------------------------------------------------------------
# Stage 1 — Builder
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /build

# Install build deps required by some wheels (rapidfuzz ships wheels, but be safe).
RUN apt-get update \
 && apt-get install --no-install-recommends -y build-essential \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Create a relocatable virtualenv at /opt/venv
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip wheel \
 && pip install -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2 — Runtime
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    APP_HOME=/app \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000 \
    PATH="/opt/venv/bin:$PATH"

# Create a non-root user for runtime security
RUN groupadd --system --gid 1001 appuser \
 && useradd  --system --uid 1001 --gid appuser --create-home --shell /usr/sbin/nologin appuser

# Minimal system libs (ca-certificates for outbound HTTPS, tini for PID 1 signals)
RUN apt-get update \
 && apt-get install --no-install-recommends -y ca-certificates tini \
 && rm -rf /var/lib/apt/lists/*

WORKDIR ${APP_HOME}

# Copy the prebuilt virtualenv from the builder stage
COPY --from=builder /opt/venv /opt/venv

# Copy application source
COPY app ./app

# Ensure the runtime user owns the app directory
RUN chown -R appuser:appuser ${APP_HOME}
USER appuser

EXPOSE 8000

# Container-level healthcheck (probes /health, falls back to 8000 if curl missing)
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; \
sys.exit(0) if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else sys.exit(1)" \
  || exit 1

# Use tini as PID 1 for proper signal forwarding & zombie reaping
ENTRYPOINT ["/usr/bin/tini", "--"]

# Launch the API with uvicorn (configurable via env vars)
CMD ["sh", "-c", "uvicorn app.main:app --host ${APP_HOST:-0.0.0.0} --port ${APP_PORT:-8000} --workers 2 --proxy-headers --forwarded-allow-ips='*' --log-level info"]
