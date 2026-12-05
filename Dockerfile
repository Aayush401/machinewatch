FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# OpenMP runtime required by LightGBM wheels on Debian slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install only the pinned runtime dependencies (backend + inference, never ml/dev)
COPY pyproject.toml ./
RUN python -c "import pathlib, tomllib; opt = tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8'))['project']['optional-dependencies']; pathlib.Path('/tmp/runtime-reqs.txt').write_text('\n'.join(opt['backend'] + opt['inference']) + '\n', encoding='utf-8')" \
    && pip install --no-cache-dir -r /tmp/runtime-reqs.txt \
    && rm -f /tmp/runtime-reqs.txt

# Copy only runtime source, migrations, model artifacts, and entrypoint
COPY backend/alembic.ini ./backend/alembic.ini
COPY backend/migrations ./backend/migrations
COPY backend/src ./backend/src
COPY ml/src ./ml/src
COPY ml/artifacts/model.joblib ml/artifacts/model_manifest.json ml/artifacts/reference_stats.json ./ml/artifacts/
COPY docker/entrypoint.sh ./docker/entrypoint.sh

RUN pip install --no-cache-dir --no-deps . \
    && sed -i 's/\r$//' /app/docker/entrypoint.sh \
    && chmod +x /app/docker/entrypoint.sh \
    && groupadd --system appuser \
    && useradd --system --gid appuser --home /app --no-create-home appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=3).read()"]

ENTRYPOINT ["/app/docker/entrypoint.sh"]
