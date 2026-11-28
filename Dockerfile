# Single-container Cloud Run image for Vernacular Voice-First Guardrailed Operations Copilot
FROM python:3.12-slim

# Prevent .pyc generation, stream JSON logs unbuffered to Cloud Logging, and configure Cloud Run port
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    PORT=8080

WORKDIR /app

# Create a dedicated non-root system user (groupadd/useradd are pre-installed in Debian slim)
RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --create-home --shell /usr/sbin/nologin appuser

# Install Python dependencies first for optimal Docker layer caching (manylinux wheels; no apt-get needed)
COPY --chown=appuser:appgroup requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Selectively copy only runtime directories (prevents leaking .venv/, .env, tests/, or PDF without .dockerignore)
COPY --chown=appuser:appgroup app ./app
COPY --chown=appuser:appgroup static ./static
COPY --chown=appuser:appgroup evals ./evals

# Ensure /app ownership and strip any host __pycache__ artifacts
RUN chown appuser:appgroup /app \
    && find /app -type d -name "__pycache__" -prune -exec rm -rf {} +

USER appuser

EXPOSE 8080

# Cloud Run manages native HTTP/TCP probes (GET /api/health) and sends SIGTERM to PID 1.
# Using exec replaces sh with uvicorn so SIGTERM triggers graceful shutdown; single worker preserves in-memory store.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
