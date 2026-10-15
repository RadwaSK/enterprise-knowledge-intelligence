"""CLI: `python -m app.embeddings.download` — fetch the embedding model once (needs network).

Downloads the public, ungated model into EMBEDDING_CACHE_DIR (git-ignored; no token needed),
then loads it offline to confirm the vector width. All later use is offline.
"""

import sys
import time

from app.config import get_settings
from app.embeddings.base import EmbeddingError
from app.embeddings.sbert import SentenceTransformerEmbedder, download_model


def main() -> int:
    settings = get_settings()
    try:
        path = download_model(settings)
        started = time.perf_counter()
        embedder = SentenceTransformerEmbedder(settings)
        load_seconds = time.perf_counter() - started
    except EmbeddingError as exc:
        print(f"DOWNLOAD/LOAD FAILED: {exc}", file=sys.stderr)
        return 1
    size_mb = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
    print(f"model:      {embedder.model_id}")
    print(f"cache:      {settings.embedding_cache_dir}")
    print(f"dimension:  {embedder.dimension}  (token window: {embedder.max_tokens})")
    print(f"loaded offline in {load_seconds:.1f}s; snapshot ~{size_mb:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
