"""Embedding as a separate, retryable step after ingestion.

For every chunk that needs a vector, in small batches:

* `pending` / `failed` (retry) -> `embedded` on success, `failed` on a batch error;
* `embedded` with a different `embedding_model` or a stale `embedded_content_sha256` is redone;
* valid, unchanged embeddings are skipped, and when nothing needs doing the model is never loaded.

Safety: one run at a time (PostgreSQL advisory lock), a single model instance per process, bounded
batches (RAM), a width check before anything is written, and updates guarded by the chunk's
content hash so a chunk replaced meanwhile is not given a stale vector. Vectors are only ever
compared by retrieval when `embedding_model` equals the configured model id.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Connection, Engine, text

from app.embeddings.base import (
    Embedder,
    EmbedderSpec,
    EmbedderUnavailableError,
    EmbeddingBusyError,
    EmbeddingDimensionError,
    vector_literal,
)

logger = logging.getLogger("app.embeddings")

EMBED_LOCK_ID = 727_002  # distinct from the ingestion lock

_NEEDS_EMBEDDING = """
    (c.embedding_status = 'pending'
     OR (c.embedding_status = 'failed' AND CAST(:retry_failed AS boolean))
     OR (c.embedding_status = 'embedded'
         AND (c.embedding_model IS DISTINCT FROM :model
              OR c.embedded_content_sha256 IS DISTINCT FROM c.content_sha256)))
"""


@dataclass
class EmbeddingReport:
    model_id: str
    total_chunks: int = 0
    selected: int = 0
    embedded: int = 0
    failed: int = 0
    skipped_valid: int = 0
    superseded: int = 0  # chunk changed while embedding; left for the next run
    truncated: int = 0  # chunks longer than the model's token window (embedding sees a prefix)
    batches: int = 0
    model_loaded: bool = False
    error_codes: list[str] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return 2 if self.failed else 0


def _count(conn: Connection, sql: str, **params: Any) -> int:
    return int(conn.execute(text(sql), params).scalar_one())


def embedding_status_counts(conn: Connection) -> list[tuple[str, str | None, int]]:
    """(status, model, chunks) rows; read-only, loads no model."""
    rows = conn.execute(
        text(
            "SELECT embedding_status, embedding_model, count(*) FROM document_chunks "
            "GROUP BY 1, 2 ORDER BY 1, 2"
        )
    )
    return [(r[0], r[1], int(r[2])) for r in rows]


def _next_batch(
    conn: Connection, spec: EmbedderSpec, after: int, size: int, retry_failed: bool
) -> list[tuple[int, str, str]]:
    rows = conn.execute(
        text(
            f"""
            SELECT c.chunk_id, c.content, c.content_sha256 FROM document_chunks c
            WHERE c.chunk_id > :after AND {_NEEDS_EMBEDDING}
            ORDER BY c.chunk_id LIMIT :n
            """  # noqa: S608 - the fragment is a module constant
        ),
        {"after": after, "n": size, "model": spec.model_id, "retry_failed": retry_failed},
    )
    return [(r[0], r[1], r[2].strip()) for r in rows]


def _mark_embedded(
    conn: Connection, model_id: str, items: list[tuple[int, str, str]], vectors: list[list[float]]
) -> tuple[int, int]:
    done = skipped = 0
    for (chunk_id, _content, sha), vector in zip(items, vectors, strict=True):
        result = conn.execute(
            text(
                """
                UPDATE document_chunks
                SET embedding = CAST(:v AS vector), embedding_status = 'embedded',
                    embedding_model = :m, embedded_content_sha256 = content_sha256
                WHERE chunk_id = :id AND content_sha256 = :sha
                """
            ),
            {"v": vector_literal(vector), "m": model_id, "id": chunk_id, "sha": sha},
        )
        if result.rowcount:
            done += 1
        else:
            skipped += 1
    return done, skipped


def _mark_failed(conn: Connection, items: list[tuple[int, str, str]]) -> None:
    conn.execute(
        text(
            """
            UPDATE document_chunks
            SET embedding = NULL, embedding_status = 'failed',
                embedding_model = NULL, embedded_content_sha256 = NULL
            WHERE chunk_id = ANY(CAST(:ids AS bigint[]))
            """
        ),
        {"ids": [i[0] for i in items]},
    )


def embed_pending(
    engine: Engine,
    spec: EmbedderSpec,
    *,
    batch_size: int = 16,
    limit: int | None = None,
    retry_failed: bool = True,
    expected_dimension: int = 384,
) -> EmbeddingReport:
    """Embed every chunk that needs it. Safe to rerun; raises EmbeddingBusyError if locked."""
    if spec.dimension != expected_dimension:
        raise EmbeddingDimensionError(
            f"embedder width {spec.dimension} != database column width {expected_dimension}"
        )
    report = EmbeddingReport(spec.model_id)
    with engine.connect() as conn:
        locked = conn.execute(
            text("SELECT pg_try_advisory_lock(:id)"), {"id": EMBED_LOCK_ID}
        ).scalar_one()
        conn.commit()
        if not locked:
            raise EmbeddingBusyError("another embedding run is in progress")
        try:
            _run(conn, spec, report, batch_size, limit, retry_failed, expected_dimension)
        finally:
            conn.rollback()
            conn.execute(text("SELECT pg_advisory_unlock(:id)"), {"id": EMBED_LOCK_ID})
            conn.commit()
    logger.info(
        "embedding run finished",
        extra={
            "event": "embedding_run",
            "embedded": report.embedded,
            "failed": report.failed,
            "skipped_valid": report.skipped_valid,
            "batches": report.batches,
        },
    )
    return report


def _run(
    conn: Connection,
    spec: EmbedderSpec,
    report: EmbeddingReport,
    batch_size: int,
    limit: int | None,
    retry_failed: bool,
    expected_dimension: int,
) -> None:
    report.total_chunks = _count(conn, "SELECT count(*) FROM document_chunks")
    report.skipped_valid = _count(
        conn,
        "SELECT count(*) FROM document_chunks c WHERE c.embedding_status = 'embedded' "
        "AND c.embedding_model = :model AND c.embedded_content_sha256 = c.content_sha256",
        model=spec.model_id,
    )
    embedder: Embedder | None = None
    after = 0
    while limit is None or report.selected < limit:
        size = batch_size if limit is None else min(batch_size, limit - report.selected)
        items = _next_batch(conn, spec, after, size, retry_failed)
        conn.rollback()  # do not hold a transaction open while the model runs
        if not items:
            break
        after = items[-1][0]
        report.selected += len(items)
        report.batches += 1
        if embedder is None:
            embedder = spec.factory()  # loaded only now that there is real work
            report.model_loaded = True
            if embedder.model_id != spec.model_id or embedder.dimension != expected_dimension:
                raise EmbedderUnavailableError("loaded model does not match the requested spec")
        texts = [content for _id, content, _sha in items]
        try:
            vectors = embedder.embed(texts)
            if len(vectors) != len(items):
                raise EmbeddingDimensionError("embedder returned a different number of vectors")
            if any(len(v) != expected_dimension for v in vectors):
                raise EmbeddingDimensionError(
                    f"embedder returned vectors that are not {expected_dimension}-dimensional"
                )
        except (EmbeddingDimensionError, EmbedderUnavailableError):
            raise  # configuration problems: write nothing, leave statuses as they are
        except Exception:  # model runtime failure for this batch: record and carry on
            _mark_failed(conn, items)
            conn.commit()
            report.failed += len(items)
            report.error_codes.append("batch_failed")
            continue
        counts = embedder.token_counts(texts)
        window = embedder.max_tokens
        if counts is not None and window:
            report.truncated += sum(1 for n in counts if n > window)
        done, skipped = _mark_embedded(conn, spec.model_id, items, vectors)
        conn.commit()
        report.embedded += done
        report.superseded += skipped
