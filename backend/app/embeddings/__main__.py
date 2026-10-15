"""CLI: `python -m app.embeddings [--status] [--limit N] [--no-retry-failed]`.

Embeds chunks that need a vector (new, failed, stale model or changed content); valid embeddings
are skipped. Use `python -m app.embeddings.download` once to fetch the model (network); this
command then runs fully offline. Exit codes: 0 ok; 1 model unavailable / busy / wrong width;
2 finished but some chunks failed (rerun to retry).
"""

import argparse
import sys

from app.config import get_settings
from app.db import make_engine
from app.embeddings.base import EmbeddingError
from app.embeddings.sbert import sbert_spec
from app.embeddings.service import embed_pending, embedding_status_counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.embeddings", description=__doc__)
    parser.add_argument("--status", action="store_true", help="show counts only; loads no model")
    parser.add_argument("--limit", type=int, default=None, help="embed at most N chunks")
    parser.add_argument(
        "--no-retry-failed", action="store_true", help="leave chunks in 'failed' alone"
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    engine = make_engine(settings.sqlalchemy_url())
    try:
        if args.status:
            with engine.connect() as conn:
                for status, model, count in embedding_status_counts(conn):
                    print(f"  {status:9} {count:4}  {model or '-'}")
            return 0
        try:
            spec = sbert_spec(settings)
            report = embed_pending(
                engine,
                spec,
                batch_size=settings.embedding_batch_size,
                limit=args.limit,
                retry_failed=not args.no_retry_failed,
                expected_dimension=settings.embedding_dimension,
            )
        except EmbeddingError as exc:
            print(f"EMBEDDING NOT RUN: {exc}", file=sys.stderr)
            return 1
    finally:
        engine.dispose()
    print(f"embedding model: {report.model_id}")
    print(f"  chunks: {report.total_chunks}, already valid (skipped): {report.skipped_valid}")
    print(f"  embedded: {report.embedded}, failed: {report.failed}, batches: {report.batches}")
    if report.truncated:
        print(
            f"  note: {report.truncated} chunk(s) exceed the model's token window; their "
            "embeddings cover only the beginning (full text is still searchable lexically)"
        )
    if not report.model_loaded:
        print("  nothing to do; model was not loaded")
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
