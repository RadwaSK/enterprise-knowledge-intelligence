"""Embedding job: status transitions, skipping, failure isolation, locking, ingestion hook.

Uses the deterministic fake embedder (plumbing only). Real-model behaviour is in
tests/test_real_embeddings.py.
"""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Connection, Engine, text

from app.embeddings.base import (
    EmbedderSpec,
    EmbedderUnavailableError,
    EmbeddingBusyError,
    EmbeddingDimensionError,
    vector_literal,
)
from app.embeddings.service import EMBED_LOCK_ID, embed_pending, embedding_status_counts
from app.ingestion.runner import IngestionReport
from tests.fakes import CountingFactory, FakeEmbedder, unavailable_spec
from tests.packtools import add_document, edit_pack

Ingest = Callable[..., IngestionReport]
LEAVE = "APX-HR-POL-003"


def scalar(db: Connection, sql: str, **params: Any) -> Any:
    db.rollback()
    return db.execute(text(sql), params).scalar_one()


def chunk_count(db: Connection) -> int:
    return int(scalar(db, "SELECT count(*) FROM document_chunks"))


@pytest.fixture
def seeded(run_ingest: Ingest, data_dir: Path, db: Connection) -> int:
    """Ingested corpus with every chunk still 'pending'; returns the chunk count."""
    run_ingest(data_dir)
    n = chunk_count(db)
    assert n == 45
    assert (
        scalar(db, "SELECT count(*) FROM document_chunks WHERE embedding_status = 'pending'") == n
    )
    return n


# --- transitions and bookkeeping ----------------------------------------------------------------


def test_pending_chunks_become_embedded_with_matching_hashes_and_unit_vectors(
    seeded: int, db_engine: Engine, db: Connection
) -> None:
    fake = FakeEmbedder()
    report = embed_pending(db_engine, CountingFactory(fake).spec(), batch_size=7)
    assert (report.embedded, report.failed, report.skipped_valid) == (seeded, 0, 0)
    assert report.batches == math.ceil(seeded / 7) and max(fake.batches) <= 7  # bounded memory
    assert report.exit_code == 0 and report.model_loaded
    rows = db.execute(
        text(
            "SELECT embedding_status, embedding_model, embedded_content_sha256 = content_sha256, "
            "embedding IS NOT NULL, vector_norm(embedding) FROM document_chunks"
        )
    ).all()
    assert len(rows) == seeded
    for status, model, same_hash, has_vector, norm in rows:
        assert (status, model, same_hash, has_vector) == ("embedded", fake.model_id, True, True)
        assert norm == pytest.approx(1.0, abs=1e-5)
    assert embedding_status_counts(db) == [("embedded", fake.model_id, seeded)]


def test_valid_unchanged_embeddings_are_skipped_and_the_model_is_not_loaded(
    seeded: int, db_engine: Engine
) -> None:
    factory = CountingFactory(FakeEmbedder())
    embed_pending(db_engine, factory.spec())
    assert factory.loads == 1
    again = embed_pending(db_engine, factory.spec())
    assert (again.selected, again.embedded, again.skipped_valid) == (0, 0, seeded)
    assert not again.model_loaded and factory.loads == 1  # nothing to do, nothing loaded


def test_a_different_model_triggers_re_embedding_and_old_vectors_are_not_mixed(
    seeded: int, db_engine: Engine, db: Connection
) -> None:
    embed_pending(db_engine, CountingFactory(FakeEmbedder("model-a@1")).spec())
    report = embed_pending(db_engine, CountingFactory(FakeEmbedder("model-b@1")).spec())
    assert report.embedded == seeded and report.skipped_valid == 0
    assert embedding_status_counts(db) == [("embedded", "model-b@1", seeded)]


def test_a_stale_content_hash_re_embeds_only_that_chunk(
    seeded: int, db_engine: Engine, db: Connection
) -> None:
    spec = CountingFactory(FakeEmbedder()).spec()
    embed_pending(db_engine, spec)
    db.execute(
        text(
            "UPDATE document_chunks SET embedded_content_sha256 = repeat('0', 64) "
            "WHERE chunk_id = (SELECT min(chunk_id) FROM document_chunks)"
        )
    )
    db.commit()
    report = embed_pending(db_engine, spec)
    assert (report.embedded, report.skipped_valid) == (1, seeded - 1)


def test_only_chunks_of_a_retried_version_are_re_embedded(
    seeded: int, run_ingest: Ingest, data_dir: Path, db_engine: Engine, db: Connection
) -> None:
    spec = CountingFactory(FakeEmbedder()).spec()
    embed_pending(db_engine, spec)
    leave_chunks = scalar(
        db,
        "SELECT count(*) FROM document_chunks c JOIN document_versions v USING (version_id) "
        "WHERE v.document_id = :d",
        d=LEAVE,
    )
    db.execute(
        text("UPDATE document_versions SET ingestion_status = 'pending' WHERE document_id = :d"),
        {"d": LEAVE},
    )
    db.commit()
    run_ingest(data_dir)  # retries the version: its chunk rows are rebuilt as 'pending'
    report = embed_pending(db_engine, spec)
    assert report.embedded == leave_chunks and report.skipped_valid == seeded - leave_chunks


def test_chunks_longer_than_the_model_window_are_counted(
    seeded: int, db_engine: Engine, db: Connection
) -> None:
    fake = FakeEmbedder(max_tokens=40)
    report = embed_pending(db_engine, CountingFactory(fake).spec())
    counts = fake.token_counts(
        [c for (c,) in db.execute(text("SELECT content FROM document_chunks"))]
    )
    assert counts is not None
    expected = sum(1 for n in counts if n > 40)
    assert report.truncated == expected and expected > 0


def test_limit_bounds_one_run_and_the_rest_follows(seeded: int, db_engine: Engine) -> None:
    spec = CountingFactory(FakeEmbedder()).spec()
    first = embed_pending(db_engine, spec, limit=10, batch_size=4)
    assert first.embedded == 10
    rest = embed_pending(db_engine, spec)
    assert rest.embedded == seeded - 10 and rest.skipped_valid == 10


# --- failures -------------------------------------------------------------------------------------


def test_failed_batches_are_isolated_recorded_and_retried(
    seeded: int, db_engine: Engine, db: Connection
) -> None:
    marker = "Schedule C"
    bad = FakeEmbedder(fail_when_text_contains=marker)
    report = embed_pending(db_engine, CountingFactory(bad).spec(), batch_size=1)
    failing = scalar(
        db, "SELECT count(*) FROM document_chunks WHERE content LIKE :m", m=f"%{marker}%"
    )
    assert report.failed == failing > 0 and report.embedded == seeded - failing
    assert report.exit_code == 2 and report.error_codes
    row = db.execute(
        text(
            "SELECT embedding IS NULL, embedding_model, embedded_content_sha256 "
            "FROM document_chunks WHERE embedding_status = 'failed' LIMIT 1"
        )
    ).one()
    assert tuple(row) == (True, None, None)

    good = CountingFactory(FakeEmbedder()).spec()
    skipped = embed_pending(db_engine, good, retry_failed=False)  # opt out of retrying
    assert (
        skipped.embedded == 0
        and scalar(db, "SELECT count(*) FROM document_chunks WHERE embedding_status = 'failed'")
        == failing
    )
    # the good model id differs from the one that embedded the rest, so everything is redone
    fixed = embed_pending(db_engine, good)
    assert (
        fixed.failed == 0
        and scalar(db, "SELECT count(*) FROM document_chunks WHERE embedding_status = 'embedded'")
        == seeded
    )


def test_a_batch_error_does_not_stop_later_batches(seeded: int, db_engine: Engine) -> None:
    bad = FakeEmbedder(fail_when_text_contains="Schedule C")
    report = embed_pending(db_engine, CountingFactory(bad).spec(), batch_size=1)
    assert report.batches == seeded  # every chunk was attempted exactly once


def test_configuration_errors_write_nothing_and_do_not_mark_chunks_failed(
    seeded: int, db_engine: Engine, db: Connection
) -> None:
    def untouched() -> bool:
        pending = scalar(
            db, "SELECT count(*) FROM document_chunks WHERE embedding_status = 'pending'"
        )
        return bool(pending == seeded)

    with pytest.raises(EmbeddingDimensionError):  # spec width != column width
        embed_pending(db_engine, CountingFactory(FakeEmbedder(dimension=3)).spec())
    assert untouched()
    with pytest.raises(EmbeddingDimensionError):  # runtime vectors have the wrong width
        embed_pending(db_engine, CountingFactory(FakeEmbedder(wrong_width=True)).spec())
    assert untouched()
    with pytest.raises(EmbedderUnavailableError):  # model not installed
        embed_pending(db_engine, unavailable_spec())
    assert untouched()


def test_only_one_embedding_run_at_a_time(seeded: int, db_engine: Engine, db: Connection) -> None:
    factory = CountingFactory(FakeEmbedder())
    with db_engine.connect() as other:
        other.execute(text("SELECT pg_advisory_lock(:id)"), {"id": EMBED_LOCK_ID})
        with pytest.raises(EmbeddingBusyError):
            embed_pending(db_engine, factory.spec())
        assert factory.loads == 0  # a busy run never loads a model
        other.execute(text("SELECT pg_advisory_unlock(:id)"), {"id": EMBED_LOCK_ID})
    assert embed_pending(db_engine, factory.spec()).embedded == seeded


def test_a_chunk_replaced_during_embedding_is_not_given_a_stale_vector(
    seeded: int, db_engine: Engine, db: Connection
) -> None:
    class Racy(FakeEmbedder):
        def embed(self, texts: Any) -> list[list[float]]:
            with db_engine.begin() as conn:  # another process rewrites chunk 1 mid-run
                conn.execute(
                    text(
                        "UPDATE document_chunks SET content_sha256 = repeat('1', 64) "
                        "WHERE chunk_id = (SELECT min(chunk_id) FROM document_chunks)"
                    )
                )
            return super().embed(texts)

    report = embed_pending(db_engine, CountingFactory(Racy()).spec(), batch_size=100)
    assert report.superseded == 1 and report.embedded == seeded - 1
    assert (
        scalar(
            db,
            "SELECT embedding_status FROM document_chunks WHERE chunk_id = "
            "(SELECT min(chunk_id) FROM document_chunks)",
        )
        == "pending"
    )


# --- ingestion integration --------------------------------------------------------------------------


def test_ingestion_triggers_embedding_as_a_separate_step_and_skips_valid_work(
    run_ingest: Ingest, data_dir: Path, db: Connection
) -> None:
    factory = CountingFactory(FakeEmbedder())
    first = run_ingest(data_dir, embedder_spec=factory.spec())
    assert first.embedding is not None and first.embedding.embedded == 45
    assert first.exit_code == 0 and first.embedding_error is None
    second = run_ingest(data_dir, embedder_spec=factory.spec())
    assert second.embedding is not None and second.embedding.embedded == 0
    assert second.embedding.skipped_valid == 45 and factory.loads == 1


def test_dry_run_never_embeds(run_ingest: Ingest, data_dir: Path, db: Connection) -> None:
    factory = CountingFactory(FakeEmbedder())
    report = run_ingest(data_dir, dry_run=True, embedder_spec=factory.spec())
    assert report.embedding is None and factory.loads == 0
    assert chunk_count(db) == 0


def test_new_versions_embed_only_their_own_chunks(
    run_ingest: Ingest, pack_copy: Path, db: Connection
) -> None:
    factory = CountingFactory(FakeEmbedder())
    run_ingest(pack_copy, embedder_spec=factory.spec())
    edit_pack(
        pack_copy,
        lambda recs, man: add_document(
            pack_copy,
            recs,
            man,
            doc_id="APX-NEW-1",
            version="1.0",
            content="Brand new policy text.",
        ),
    )
    report = run_ingest(pack_copy, embedder_spec=factory.spec())
    assert report.embedding is not None
    assert (report.embedding.embedded, report.embedding.skipped_valid) == (1, 45)


def test_embedding_trouble_does_not_undo_ingestion_and_can_be_retried(
    run_ingest: Ingest, data_dir: Path, db_engine: Engine, db: Connection
) -> None:
    report = run_ingest(data_dir, embedder_spec=unavailable_spec())
    assert report.embedding is None and report.embedding_error == "EmbedderUnavailableError"
    assert report.exit_code == 2  # needs attention, but ingestion itself stands
    assert scalar(db, "SELECT count(*) FROM document_versions") == 8
    assert (
        scalar(db, "SELECT count(*) FROM document_chunks WHERE embedding_status = 'pending'") == 45
    )
    retry = embed_pending(db_engine, CountingFactory(FakeEmbedder()).spec())  # the explicit command
    assert retry.embedded == 45


def test_a_failing_batch_during_ingestion_is_reported_not_raised(
    run_ingest: Ingest, data_dir: Path, db: Connection
) -> None:
    spec: EmbedderSpec = CountingFactory(FakeEmbedder(fail_when_text_contains="Schedule C")).spec()
    report = run_ingest(data_dir, embedder_spec=spec, embedding_batch_size=1)
    assert report.embedding is not None and report.embedding.failed > 0 and report.exit_code == 2


def test_vector_literal_format() -> None:
    assert vector_literal([1, 0.5, -0.25]) == "[1,0.5,-0.25]"
    assert vector_literal([1 / 3]) == "[0.33333333]"
