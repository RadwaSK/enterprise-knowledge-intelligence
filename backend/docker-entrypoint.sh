#!/usr/bin/env bash
# Runs on every container start. Each step is idempotent and safe to repeat:
# migrations no-op if already applied, model downloads skip if already cached in the
# ekip_models volume, and ingestion skips documents that are already loaded unchanged.
set -euo pipefail

echo "==> Applying database migrations..."
python -m alembic upgrade head

echo "==> Ensuring local models are downloaded (cached in /models after the first run)..."
python -m app.embeddings.download
python -m app.generation.download

echo "==> Loading and embedding the supplied documents..."
set +e
python -m app.ingestion --embed
code=$?
set -e
if [ "$code" -eq 1 ]; then
    echo "ingestion failed (setup problem); not starting the API" >&2
    exit 1
fi
# exit code 2 ("completed, something needs review") is not fatal for container startup.

echo "==> Starting the API on :8000..."
exec uvicorn app.api.main:app_factory --factory --host 0.0.0.0 --port 8000
