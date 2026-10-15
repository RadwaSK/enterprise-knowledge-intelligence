"""Orchestrates one ingestion run: verify the pack, plan, stage objects, apply to PostgreSQL.

Order of operations (nothing is written anywhere until the supplied pack verifies):
1. `validate_pack` (schemas, manifest/corpus reconciliation, access rules, SHA-256 checksums).
2. Take a session advisory lock so two runs cannot interleave, read stored state, build the plan.
3. Stage immutable objects (original file + normalized text) in managed storage for each new
   version, and restore objects that went missing for known versions. Storage writes cannot be
   rolled back with the database, so they are write-once and idempotent: after any later failure
   a rerun finds identical objects and carries on. A version whose objects cannot be stored
   safely is skipped and reported; the others proceed.
4. In one transaction, apply inserts/updates/flags. A separate `ingestion_jobs` row records the
   run and survives a failed transaction.
5. Optionally (when an embedder spec is supplied) run the embedding step as a *separate*,
   retryable stage after the commit. Its failure never undoes ingestion; it is reported and the
   embedding command can be rerun.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import OperationalError

from app.chunking import Chunk, ChunkingError, chunk_content, validate_chunks
from app.datapack import load_corpus, load_entitlements, validate_pack
from app.db import expected_head
from app.embeddings.base import EmbedderSpec, EmbeddingError
from app.embeddings.service import EmbeddingReport, embed_pending
from app.hashing import sha256_bytes, sha256_file
from app.ingestion import repository as repo
from app.ingestion.models import AclPlan, ExistingVersion, Key, SourceVersion, VersionPlan
from app.ingestion.planner import INCREMENTAL, SEED, plan_acl, plan_versions
from app.storage import (
    DocumentStorage,
    ImmutableObjectError,
    InvalidUriError,
    StorageError,
    StorageIntegrityError,
    document_uris,
)
from app.storage.integrity import IntegrityProblem, verify_storage


class IngestionBlocked(RuntimeError):
    """The supplied pack failed verification; nothing was written."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__(f"pack verification failed ({len(problems)} problems)")
        self.problems = problems


class SchemaNotReady(RuntimeError):
    """Migrations have not been applied (or the vector extension is missing)."""


class DatabaseUnavailable(RuntimeError):
    """The database could not be reached."""


@dataclass
class IngestionReport:
    mode: str
    dry_run: bool
    counts: dict[str, int] = field(default_factory=dict)
    conflicts: list[Key] = field(default_factory=list)
    blocked_activations: list[Key] = field(default_factory=list)
    missing: list[Key] = field(default_factory=list)
    unmapped_status: list[Key] = field(default_factory=list)
    chunking_failed: list[Key] = field(default_factory=list)
    storage_problems: list[tuple[Key, str]] = field(default_factory=list)
    acl_changed: bool = False
    job_id: int | None = None
    embedding: EmbeddingReport | None = None
    embedding_error: str | None = None  # why embedding could not run (ingestion itself stands)

    @property
    def exit_code(self) -> int:
        """0 = clean; 2 = something needs a human (conflict, unstorable version, embedding)."""
        embedding_trouble = self.embedding_error is not None or bool(
            self.embedding and self.embedding.failed
        )
        return 2 if self.conflicts or self.storage_problems or embedding_trouble else 0


@dataclass
class Staged:
    uris: dict[Key, tuple[str, str]] = field(default_factory=dict)  # new versions stored
    problems: list[tuple[Key, str]] = field(default_factory=list)
    objects_written: int = 0
    restored: list[Key] = field(default_factory=list)


def run_ingestion(
    engine: Engine,
    data_dir: Path,
    storage: DocumentStorage,
    *,
    dry_run: bool = False,
    embedder_spec: EmbedderSpec | None = None,
    embedding_batch_size: int = 16,
    embedding_dimension: int = 384,
) -> IngestionReport:
    """Ingest the pack; with `embedder_spec`, then embed pending chunks as a separate step."""
    problems = validate_pack(data_dir).problems
    if problems:
        raise IngestionBlocked(problems)

    source = [SourceVersion.from_record(r, data_dir) for r in load_corpus(data_dir)]
    source_by_key = {s.key: s for s in source}
    entitlements = load_entitlements(data_dir)
    corpus_sha = sha256_file(data_dir / "normalized" / "corpus.jsonl")
    entitlements_sha = sha256_file(data_dir / "access" / "entitlements.json")

    try:
        with engine.connect() as conn:
            _check_schema(conn)
            if dry_run:
                return _plan_only(conn, storage, source, entitlements)
            conn.execute(text("SELECT pg_advisory_lock(:id)"), {"id": repo.ADVISORY_LOCK_ID})
            conn.commit()
            try:
                report = _execute(
                    conn,
                    storage,
                    source,
                    source_by_key,
                    entitlements,
                    corpus_sha,
                    entitlements_sha,
                )
            finally:
                conn.rollback()
                conn.execute(text("SELECT pg_advisory_unlock(:id)"), {"id": repo.ADVISORY_LOCK_ID})
                conn.commit()
        if embedder_spec is not None:
            _embed_after_ingestion(
                engine, report, embedder_spec, embedding_batch_size, embedding_dimension
            )
        return report
    except OperationalError as exc:
        raise DatabaseUnavailable("database operation failed or database unreachable") from exc


def _embed_after_ingestion(
    engine: Engine,
    report: IngestionReport,
    spec: EmbedderSpec,
    batch_size: int,
    expected_dimension: int,
) -> None:
    """Run the embedding stage; ingestion is already committed, so problems are only reported."""
    try:
        report.embedding = embed_pending(
            engine, spec, batch_size=batch_size, expected_dimension=expected_dimension
        )
    except EmbeddingError as exc:
        report.embedding_error = type(exc).__name__


def verify_stored(engine: Engine, storage: DocumentStorage) -> tuple[int, list[IntegrityProblem]]:
    """Read-only: check every stored version against managed storage (hashes, URIs, chunks)."""
    try:
        with engine.connect() as conn:
            _check_schema(conn)
            checked, problems = verify_storage(conn, storage)
            conn.rollback()
            return checked, problems
    except OperationalError as exc:
        raise DatabaseUnavailable("database operation failed or database unreachable") from exc


def _check_schema(conn: Connection) -> None:
    has_alembic = conn.execute(text("SELECT to_regclass('alembic_version')")).scalar_one()
    if has_alembic is None:
        raise SchemaNotReady("no schema found; run `alembic upgrade head` first")
    current = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one_or_none()
    if current != expected_head():
        raise SchemaNotReady(f"schema at {current!r}, expected {expected_head()!r}; run migrations")
    if conn.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")).first() is None:
        raise SchemaNotReady("pgvector extension 'vector' is not installed")
    conn.rollback()


def _plan(
    conn: Connection, source: list[SourceVersion], entitlements: Any
) -> tuple[VersionPlan, AclPlan, dict[Key, ExistingVersion]]:
    existing = repo.load_existing(conn)
    mode = SEED if not existing else INCREMENTAL
    plan = plan_versions(source, existing, mode)
    rules, overrides = repo.load_acl(conn)
    return plan, plan_acl(entitlements, rules, overrides), existing


def _plan_only(
    conn: Connection,
    storage: DocumentStorage,
    source: list[SourceVersion],
    entitlements: Any,
) -> IngestionReport:
    plan, acl_plan, existing = _plan(conn, source, entitlements)
    conn.rollback()
    report = _report(plan, acl_plan, Staged(), dry_run=True, job_id=None)
    restorable = _versions_needing_objects(plan, existing, {s.key for s in source}, storage)
    report.counts["objects_to_restore"] = len(restorable)
    return report


def _execute(
    conn: Connection,
    storage: DocumentStorage,
    source: list[SourceVersion],
    source_by_key: dict[Key, SourceVersion],
    entitlements: Any,
    corpus_sha: str,
    entitlements_sha: str,
) -> IngestionReport:
    plan, acl_plan, existing = _plan(conn, source, entitlements)
    job_id = repo.create_job(conn, plan.mode, corpus_sha, entitlements_sha, checksums_ok=True)
    conn.commit()  # the job row must survive a failed apply
    try:
        staged = _stage(storage, plan, existing, source_by_key)
        plan.new = [n for n in plan.new if n.source.key in staged.uris]
        report = _report(plan, acl_plan, staged, dry_run=False, job_id=job_id)
        report.chunking_failed = _apply(conn, job_id, plan, acl_plan, staged, source_by_key)
        repo.finish_job(conn, job_id, "completed", report.counts)
        conn.commit()
    except Exception:
        conn.rollback()
        repo.finish_job(conn, job_id, "failed", {"error": "apply_failed"})
        conn.commit()
        raise
    return report


def _report(
    plan: VersionPlan, acl_plan: AclPlan, staged: Staged, *, dry_run: bool, job_id: int | None
) -> IngestionReport:
    blocked = [n.source.key for n in plan.new if n.activation_blocked]
    blocked += [u.existing.key for u in plan.metadata_updates if "source_status" in u.blocked]
    unmapped = [n.source.key for n in plan.new if not n.status_mapped]
    unmapped += [u.existing.key for u in plan.metadata_updates if not u.status_mapped]
    return IngestionReport(
        mode=plan.mode,
        dry_run=dry_run,
        counts={
            "new": len(plan.new),
            "changed": len(plan.conflicts),
            "unchanged": len(plan.unchanged),
            "metadata_changed": len(plan.metadata_updates),
            "missing": len(plan.missing),
            "restored": len(plan.restored),
            "retried": len(plan.retry),
            "blocked_activations": len(blocked),
            "objects_written": staged.objects_written,
            "objects_restored": len(staged.restored),
            "storage_problems": len(staged.problems),
        },
        conflicts=[c.key for c in plan.conflicts],
        blocked_activations=blocked,
        missing=[m.key for m in plan.missing],
        unmapped_status=unmapped,
        storage_problems=staged.problems,
        acl_changed=acl_plan.changed,
        job_id=job_id,
    )


# --- storage staging -----------------------------------------------------------------------


def _store_version(
    storage: DocumentStorage, src: SourceVersion, source_uri: str, normalized_uri: str
) -> int:
    """Write (idempotently) and read-back-verify both objects; returns objects newly created."""
    original = src.original_file.read_bytes()
    if sha256_bytes(original) != src.original_sha256:
        raise StorageIntegrityError("original file changed while ingesting")
    created = int(storage.put(source_uri, original).created)
    created += int(storage.put(normalized_uri, src.content.encode("utf-8")).created)
    storage.verify(source_uri, src.original_sha256)
    storage.verify(normalized_uri, src.content_sha256)
    return created


def _problem_code(exc: Exception) -> str:
    if isinstance(exc, ImmutableObjectError):
        return "immutable_conflict"
    if isinstance(exc, InvalidUriError):
        return "invalid_key"
    if isinstance(exc, StorageIntegrityError):
        return "integrity"
    return "io_error"


def _versions_needing_objects(
    plan: VersionPlan,
    existing: dict[Key, ExistingVersion],
    source_keys: set[Key],
    storage: DocumentStorage,
) -> list[ExistingVersion]:
    conflicted = {c.key for c in plan.conflicts}
    return [
        stored
        for key, stored in sorted(existing.items())
        if key in source_keys
        and key not in conflicted
        and not (storage.exists(stored.source_uri) and storage.exists(stored.normalized_text_uri))
    ]


def _stage(
    storage: DocumentStorage,
    plan: VersionPlan,
    existing: dict[Key, ExistingVersion],
    source_by_key: dict[Key, SourceVersion],
) -> Staged:
    staged = Staged()
    for new in plan.new:
        src = new.source
        try:
            source_uri, normalized_uri = document_uris(
                src.document_id, src.version, src.original_extension
            )
            staged.objects_written += _store_version(storage, src, source_uri, normalized_uri)
        except (StorageError, OSError) as exc:
            staged.problems.append((src.key, _problem_code(exc)))
        else:
            staged.uris[src.key] = (source_uri, normalized_uri)
    # Known versions whose managed objects disappeared: put the identical bytes back (the source
    # hash equals the stored hash, otherwise the version would be a conflict and skipped here).
    for stored in _versions_needing_objects(plan, existing, set(source_by_key), storage):
        try:
            staged.objects_written += _store_version(
                storage, source_by_key[stored.key], stored.source_uri, stored.normalized_text_uri
            )
        except (StorageError, OSError) as exc:
            staged.problems.append((stored.key, _problem_code(exc)))
        else:
            staged.restored.append(stored.key)
    return staged


# --- database apply ------------------------------------------------------------------------


def _safe_chunks(content: str) -> list[Chunk] | None:
    try:
        chunks = chunk_content(content)
        validate_chunks(content, chunks)
        return chunks
    except ChunkingError:
        return None


def _apply(
    conn: Connection,
    job_id: int,
    plan: VersionPlan,
    acl_plan: AclPlan,
    staged: Staged,
    source_by_key: dict[Key, SourceVersion],
) -> list[Key]:
    chunking_failed: list[Key] = []

    for new in plan.new:
        src = new.source
        source_uri, normalized_uri = staged.uris[src.key]
        version_id = repo.insert_version(
            conn, job_id, src, new.lifecycle_state, "pending", source_uri, normalized_uri
        )
        chunks = _safe_chunks(src.content)
        status = "indexed" if chunks else "failed"
        repo.replace_chunks(conn, version_id, src.key, chunks or [], status=status)
        repo.audit(
            conn,
            job_id,
            "version_created",
            src.key,
            {
                "lifecycle_state": new.lifecycle_state,
                "ingestion_status": status,
                "origin_path": src.origin_path,
                "original_sha256": src.original_sha256,
                "content_sha256": src.content_sha256,
            },
        )
        if new.activation_blocked:
            repo.audit(
                conn,
                job_id,
                "activation_blocked",
                src.key,
                {"supplied_status": src.metadata["source_status"], "held_as": "pending"},
            )
        if not chunks:
            chunking_failed.append(src.key)
            repo.audit(conn, job_id, "chunking_failed", src.key, {})

    if acl_plan.changed:
        repo.apply_acl(conn, acl_plan)
        if (
            acl_plan.rules_add
            or acl_plan.rules_remove
            or acl_plan.overrides_add
            or acl_plan.overrides_remove
        ):
            repo.audit(
                conn,
                job_id,
                "acl_updated",
                None,
                {
                    "rules_added": sorted(acl_plan.rules_add),
                    "rules_removed": sorted(acl_plan.rules_remove),
                    "overrides_added": sorted(acl_plan.overrides_add),
                    "overrides_removed": sorted(acl_plan.overrides_remove),
                },
            )

    for update in plan.metadata_updates:
        key = update.existing.key
        if update.applied:
            repo.update_metadata(
                conn, update.existing.version_id, update.new_metadata, update.new_lifecycle_state
            )
            repo.audit(
                conn, job_id, "metadata_updated", key, repo.security_change_detail(update.applied)
            )
        for name, (_, proposed) in update.blocked.items():
            repo.audit_once(
                conn,
                job_id,
                "activation_blocked",
                key,
                {
                    "field": name,
                    "proposed": proposed,
                    "held_as": update.existing.lifecycle_state,
                },
            )

    for stored in plan.restored:
        repo.set_source_presence(conn, stored.version_id, "present")
        repo.audit(conn, job_id, "source_restored", stored.key, {})
    for stored in plan.missing:
        repo.set_source_presence(conn, stored.version_id, "missing")
        repo.audit(conn, job_id, "source_missing", stored.key, {})

    for key in staged.restored:
        repo.audit(conn, job_id, "storage_restored", key, {})

    for stored in plan.retry:
        chunks = _safe_chunks(source_by_key[stored.key].content)
        repo.replace_chunks(
            conn,
            stored.version_id,
            stored.key,
            chunks or [],
            status="indexed" if chunks else "failed",
        )
        if chunks:
            repo.audit(conn, job_id, "rechunked", stored.key, {"reason": "retry"})
        else:
            chunking_failed.append(stored.key)
            repo.audit_once(conn, job_id, "chunking_failed", stored.key, {})

    for conflict in plan.conflicts:
        repo.audit_once(
            conn,
            job_id,
            "content_conflict",
            conflict.key,
            {
                "kind": conflict.kind,
                "stored_sha256": conflict.stored_sha256,
                "source_sha256": conflict.source_sha256,
            },
        )
    return chunking_failed
