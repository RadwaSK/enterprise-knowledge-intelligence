# Backend container: Python API + local CPU embeddings + local CPU generation (llama.cpp).
# Everything the backend needs (Postgres driver, PyTorch CPU, llama-cpp-python, FastAPI) is
# installed here, so the host machine only needs Docker.
FROM python:3.13-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY app ./app
COPY tests ./tests
COPY migrations ./migrations
COPY alembic.ini ./

# Includes the "dev" extra (pytest/ruff/mypy) so tests and checks can run inside this same
# container via `docker compose exec backend ...` — no separate Python environment needed.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir "torch==2.14.1+cpu" \
         --index-url https://download.pytorch.org/whl/cpu \
         --extra-index-url https://pypi.org/simple \
    && pip install --no-cache-dir -e ".[embeddings,generation,api,dev]" \
         --extra-index-url https://download.pytorch.org/whl/cpu \
         --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# Local object storage, model cache, and the supplied documents are mounted as volumes (see
# docker-compose.yml), not baked into the image, so model downloads survive a rebuild.
ENV DATA_DIR=/data \
    STORAGE_DIR=/storage \
    EMBEDDING_CACHE_DIR=/models \
    POSTGRES_HOST=db \
    POSTGRES_PORT=5432

COPY docker-entrypoint.sh /app/docker-entrypoint.sh
RUN chmod +x /app/docker-entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/app/docker-entrypoint.sh"]
