"""Integration tests against a real PostgreSQL + pgvector instance (isolated `*_test` database)
with managed storage in a temporary directory."""

import json
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from sqlalchemy import Connection, Engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.chunking import ChunkingError
from app.config import get_settings
from app.datapack import load_corpus, load_entitlements
from app.db import alembic_config, make_engine
from app.hashing import sha256_file, sha256_text
from app.ingestion import repository, runner
from app.ingestion.runner import (
    IngestionBlocked,
    IngestionReport,
    SchemaNotReady,
    run_ingestion,
    verify_stored,
)
from app.storage import LocalDocumentStorage, document_uris
from app.storage.integrity import IntegrityProblem
from tests.packtools import (
    add_document,
    edit_pack,
    find,
    replace_original,
    rewrite_checksums,
    set_field,
)

POL = "APX-PROC-POL-014"
CASE = "APX-HR-CASE-778"
LEAVE = "APX-HR-POL-003"

Ingest = Callable[..., IngestionReport]
Verify = Callable[[], tuple[int, list[IntegrityProblem]]]


@pytest.fixture
def ingest(db_engine: Engine, storage: LocalDocumentStorage) -> Ingest:
    def run(pack: Path, **kwargs: Any) -> IngestionReport:
        return run_ingestion(db_engine, pack, storage, **kwargs)

    return run


@pytest.fixture
def verify(db_engine: Engine, storage: LocalDocumentStorage) -> Verify:
    return lambda: verify_stored(db_engine, storage)


def scalar(db: Connection, sql: str, **params: Any) -> Any:
    return db.execute(text(sql), params).scalar_one()


def rows(db: Connection, sql: str, **params: Any) -> list[tuple[Any, ...]]:
    return [tuple(r) for r in db.execute(text(sql), params)]


def storage_state(storage: LocalDocumentStorage) -> dict[str, tuple[str, int]]:
    """Every managed object as {relative path: (sha256, mtime_ns)}; proves objects are not rewritten."""
    root = storage.root / "documents"
    if not root.exists():
        return {}
    return {
        p.relative_to(root).as_posix(): (sha256_file(p), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def remove_object(storage: LocalDocumentStorage, uri: str) -> None:
    path = storage.resolve(uri)
    path.chmod(stat.S_IWRITE | stat.S_IREAD)
    path.unlink()


def corrupt_object(storage: LocalDocumentStorage, uri: str, data: bytes) -> None:
    """Overwrite an object outside the storage API, as disk corruption or tampering would."""
    path = storage.resolve(uri)
    path.chmod(stat.S_IWRITE | stat.S_IREAD)
    path.write_bytes(data)


def uris(doc: str, version: str, ext: str) -> tuple[str, str]:
    return document_uris(doc, version, ext)


def snapshot(db: Connection) -> dict[str, list[tuple[Any, ...]]]:
    """Database state that must not change on a no-op re-ingestion."""
    db.rollback()
    return {
        "documents": rows(db, "SELECT document_id FROM documents ORDER BY 1"),
        "versions": rows(
            db,
            "SELECT version_id, document_id, version, title, source_status, lifecycle_state, "
            "effective_date, classification, source_uri, normalized_text_uri, original_sha256, "
            "content_sha256, metadata_sha256, ingestion_status, source_presence "
            "FROM document_versions ORDER BY 1",
        ),
        "chunks": rows(
            db,
            "SELECT chunk_id, chunk_key, content_sha256, ordinal FROM document_chunks ORDER BY 1",
        ),
        "groups": rows(db, "SELECT * FROM document_version_groups ORDER BY 1, 2"),
        "rules": rows(db, "SELECT * FROM acl_classification_rules ORDER BY 1, 3"),
        "overrides": rows(db, "SELECT * FROM acl_document_overrides ORDER BY 1, 2"),
    }


CONTENT_SHA = 11  # index of content_sha256 in snapshot()["versions"] rows


def events(db: Connection, event_type: str) -> int:
    db.rollback()
    return int(scalar(db, "SELECT count(*) FROM audit_events WHERE event_type = :t", t=event_type))


# --- migrations and extension -------------------------------------------------------------------


def test_vector_extension_installed(db: Connection) -> None:
    assert scalar(db, "SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    assert scalar(db, "SELECT '[1,2,3]'::vector(3) <=> '[1,2,3]'::vector(3)") == 0


def test_schema_tables_exist(db: Connection) -> None:
    present = {
        r[0] for r in rows(db, "SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
    }
    assert present >= {
        "documents",
        "document_versions",
        "document_chunks",
        "document_version_groups",
        "acl_classification_rules",
        "acl_document_overrides",
        "ingestion_jobs",
        "audit_events",
        "alembic_version",
    }


def test_document_versions_columns_after_storage_refactor(db: Connection) -> None:
    columns = {
        r[0]
        for r in rows(
            db,
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'document_versions'",
        )
    }
    assert {"source_uri", "normalized_text_uri", "original_sha256", "content_sha256"} <= columns
    assert {"metadata_sha256", "lifecycle_state", "ingestion_status", "source_presence"} <= columns
    assert not columns & {"content", "source_path", "metadata_provenance", "chunker_version"}
    chunk_columns = {
        r[0]
        for r in rows(
            db,
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'document_chunks'",
        )
    }
    assert {
        "chunk_id",
        "chunk_key",
        "version_id",
        "ordinal",
        "chunk_type",
        "section_label",
        "char_start",
        "char_end",
        "content",
        "content_sha256",
        "tsv",
        "embedding",
        "embedding_status",
        "embedding_model",
        "embedded_content_sha256",
    } <= chunk_columns


def test_migration_downgrade_and_upgrade_are_repeatable(test_db_url: URL, db: Connection) -> None:
    db.commit()
    db.close()
    config = alembic_config(test_db_url)
    command.downgrade(config, "base")
    engine = make_engine(test_db_url)
    try:
        with engine.connect() as conn:
            left = {
                r[0]
                for r in conn.execute(
                    text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
                )
            }
        assert left <= {"alembic_version"}
    finally:
        engine.dispose()
    command.upgrade(config, "head")
    command.upgrade(config, "head")  # re-running at head is a no-op


# --- seed ingestion ----------------------------------------------------------------------------


def test_seed_ingestion_loads_everything(ingest: Ingest, data_dir: Path, db: Connection) -> None:
    report = ingest(data_dir)
    records = load_corpus(data_dir)
    assert report.mode == "seed" and report.exit_code == 0
    assert report.counts["new"] == len(records) == 8
    assert report.counts["objects_written"] == 16  # original + normalized per version
    assert scalar(db, "SELECT count(*) FROM documents") == len({r.document_id for r in records})
    assert scalar(db, "SELECT count(*) FROM document_versions") == len(records)
    assert scalar(db, "SELECT count(*) FROM document_chunks") >= len(records)
    assert scalar(db, "SELECT to_regclass('document_relationships')") is None
    assert scalar(db, "SELECT count(*) FROM ingestion_jobs WHERE status = 'completed'") == 1
    assert {r[0] for r in rows(db, "SELECT ingestion_status FROM document_versions")} == {"indexed"}


def test_two_versions_of_same_document_id_preserved(
    ingest: Ingest, data_dir: Path, db: Connection
) -> None:
    ingest(data_dir)
    got = {
        r[0]: r[1:]
        for r in rows(
            db,
            "SELECT version, source_status, lifecycle_state, effective_date::text, source_uri, "
            "normalized_text_uri FROM document_versions WHERE document_id = :d",
            d=POL,
        )
    }
    assert set(got) == {"2.1", "3.0"}
    assert got["2.1"][:3] == ("Retired", "retired", "2024-03-15")
    assert got["3.0"][:3] == ("Current", "active", "2026-07-01")
    assert got["2.1"][3:] == (
        f"local://documents/{POL}/v2.1/original.pdf",
        f"local://documents/{POL}/v2.1/normalized.txt",
    )
    assert got["3.0"][3:] == (
        f"local://documents/{POL}/v3.0/original.docx",  # extension follows the real file
        f"local://documents/{POL}/v3.0/normalized.txt",
    )
    keys = {r[0] for r in rows(db, "SELECT chunk_key FROM document_chunks")}
    assert any(k.startswith(f"{POL}@2.1#") for k in keys)
    assert any(k.startswith(f"{POL}@3.0#") for k in keys)


def test_stored_metadata_matches_supplied_records(
    ingest: Ingest, data_dir: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    ingest(data_dir)
    for rec in load_corpus(data_dir):
        row = rows(
            db,
            "SELECT title, source_status, effective_date::text, classification, source_uri, "
            "normalized_text_uri, original_sha256, content_sha256 FROM document_versions "
            "WHERE document_id = :d AND version = :v",
            d=rec.document_id,
            v=rec.version,
        )[0]
        ext = Path(rec.source_path).suffix.lstrip(".")
        assert row[:4] == (rec.title, rec.status, rec.effective_date, rec.classification)
        assert row[4:6] == uris(rec.document_id, rec.version, ext)
        assert row[6].strip() == sha256_file(data_dir / rec.source_path)
        assert row[7].strip() == sha256_text(rec.content)
        groups = {
            r[0]
            for r in rows(
                db,
                "SELECT g.group_name FROM document_version_groups g JOIN document_versions v "
                "USING (version_id) WHERE v.document_id = :d AND v.version = :v",
                d=rec.document_id,
                v=rec.version,
            )
        }
        assert groups == set(rec.allowed_groups)


def test_original_and_normalized_objects_are_stored_and_hash_verified(
    ingest: Ingest, data_dir: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    ingest(data_dir)
    for rec in load_corpus(data_dir):
        source_uri, normalized_uri = rows(
            db,
            "SELECT source_uri, normalized_text_uri FROM document_versions "
            "WHERE document_id = :d AND version = :v",
            d=rec.document_id,
            v=rec.version,
        )[0]
        pack_file = data_dir / rec.source_path
        assert storage.get(source_uri) == pack_file.read_bytes()  # exact bytes of the original
        assert storage.get(normalized_uri) == rec.content.encode("utf-8")  # text kept verbatim
        storage.verify(source_uri, sha256_file(pack_file))
        storage.verify(normalized_uri, sha256_text(rec.content))
        assert not storage.resolve(normalized_uri).stat().st_mode & stat.S_IWRITE
    assert len(storage_state(storage)) == 16
    assert (storage.root / "documents" / POL / "v2.1" / "original.pdf").is_file()
    assert (storage.root / "documents" / POL / "v3.0" / "original.docx").is_file()
    assert (storage.root / "documents" / POL / "v3.0" / "normalized.txt").is_file()
    assert list((storage.root / ".staging").iterdir()) == []


def test_acl_metadata_preserved(ingest: Ingest, data_dir: Path, db: Connection) -> None:
    ingest(data_dir)
    ent = load_entitlements(data_dir)
    assert ent.default_rule == "deny"
    assert scalar(db, "SELECT to_regclass('acl_policy')") is None
    assert {
        tuple(r)
        for r in rows(
            db, "SELECT rule_id, classification, group_name FROM acl_classification_rules"
        )
    } == {(r.rule_id, r.classification, g) for r in ent.rules for g in r.allow_groups}
    assert {
        tuple(r)
        for r in rows(db, "SELECT document_id, group_name, effect FROM acl_document_overrides")
    } == {
        (o.document_id, g, effect)
        for o in ent.document_overrides
        for effect, groups in (("allow", o.allow_groups), ("deny", o.deny_groups))
        for g in groups
    }
    denied = {
        r[0]
        for r in rows(db, "SELECT group_name FROM acl_document_overrides WHERE effect = 'deny'")
    }
    assert {"engineering", "procurement"} <= denied


def test_chunks_are_well_formed_and_match_the_stored_normalized_text(
    ingest: Ingest, data_dir: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    ingest(data_dir)
    seen: set[str] = set()
    for key, doc, ver, normalized_uri, start, end, content, sha in rows(
        db,
        "SELECT c.chunk_key, v.document_id, v.version, v.normalized_text_uri, c.char_start, "
        "c.char_end, c.content, c.content_sha256 "
        "FROM document_chunks c JOIN document_versions v USING (version_id)",
    ):
        assert key == f"{doc}@{ver}#{int(key.rsplit('#', 1)[1]):04d}" and key not in seen
        seen.add(key)
        stored_text = storage.get(normalized_uri).decode("utf-8")
        assert stored_text[start:end] == content  # offsets refer to the stored object
        assert sha.strip() == sha256_text(content)
    assert rows(
        db,
        "SELECT 1 FROM document_chunks WHERE tsv @@ plainto_tsquery('english', 'Schedule C')",
    )
    # embeddings are not produced in this phase
    assert scalar(db, "SELECT count(*) FROM document_chunks WHERE embedding IS NOT NULL") == 0
    assert {r[0] for r in rows(db, "SELECT embedding_status FROM document_chunks")} == {"pending"}


def test_chunk_offsets_survive_unicode_and_control_characters(
    ingest: Ingest, pack_copy: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    body = "Überschrift — “quoted” text\n\x7f bullet with DEL\n1. Numbered 😀 heading\nTail text.\n"
    edit_pack(
        pack_copy,
        lambda recs, man: add_document(
            pack_copy, recs, man, doc_id="APX-UNI-1", version="1.0", content=body
        ),
    )
    ingest(pack_copy)
    ingest(pack_copy)
    uri = scalar(
        db, "SELECT normalized_text_uri FROM document_versions WHERE document_id='APX-UNI-1'"
    )
    assert storage.get(uri).decode("utf-8") == body
    for start, end, content in rows(
        db,
        "SELECT c.char_start, c.char_end, c.content FROM document_chunks c "
        "JOIN document_versions v USING (version_id) WHERE v.document_id = 'APX-UNI-1'",
    ):
        assert body[start:end] == content


# --- idempotence ---------------------------------------------------------------------------------


def test_repeated_ingestion_is_idempotent(
    ingest: Ingest, data_dir: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    first = ingest(data_dir)
    before = snapshot(db)
    objects_before = storage_state(storage)
    audit_before = scalar(db, "SELECT count(*) FROM audit_events")
    second = ingest(data_dir)
    third = ingest(data_dir)
    assert snapshot(db) == before  # same ids, same hashes, no duplicates
    assert storage_state(storage) == objects_before  # nothing rewritten (hashes and mtimes)
    assert scalar(db, "SELECT count(*) FROM audit_events") == audit_before
    assert (first.mode, second.mode, third.mode) == ("seed", "incremental", "incremental")
    for report in (second, third):
        assert report.counts["new"] == 0 and report.counts["unchanged"] == 8
        assert report.counts["objects_written"] == 0 and not report.acl_changed
    assert scalar(db, "SELECT count(*) FROM ingestion_jobs") == 3


def test_dry_run_writes_nothing(
    ingest: Ingest, data_dir: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    report = ingest(data_dir, dry_run=True)
    assert report.dry_run and report.counts["new"] == 8 and report.job_id is None
    assert scalar(db, "SELECT count(*) FROM document_versions") == 0
    assert scalar(db, "SELECT count(*) FROM ingestion_jobs") == 0
    assert not storage.root.exists()


# --- new and updated content ------------------------------------------------------------------


def test_new_version_is_pending_and_old_versions_untouched(
    ingest: Ingest, pack_copy: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    ingest(pack_copy)
    before = {r[0:3]: r for r in snapshot(db)["versions"]}
    objects_before = storage_state(storage)

    edit_pack(
        pack_copy,
        lambda recs, man: add_document(
            pack_copy, recs, man, doc_id=POL, version="4.0", content="Version four of the policy."
        ),
    )
    report = ingest(pack_copy)
    assert report.counts["new"] == 1 and report.counts["unchanged"] == 8
    assert report.blocked_activations == [(POL, "4.0")]
    state = rows(
        db,
        "SELECT version, lifecycle_state, source_status FROM document_versions "
        "WHERE document_id = :d ORDER BY version",
        d=POL,
    )
    assert state == [
        ("2.1", "retired", "Retired"),
        ("3.0", "active", "Current"),
        ("4.0", "pending", "Current"),
    ]
    after = {r[0:3]: r for r in snapshot(db)["versions"]}
    for key, row in before.items():
        assert after[key] == row  # earlier versions are unchanged
    objects_after = storage_state(storage)
    for path, entry in objects_before.items():
        assert objects_after[path] == entry  # and so are their stored objects
    assert f"{POL}/v4.0/normalized.txt" in objects_after and len(objects_after) == 18
    assert events(db, "activation_blocked") == 1


def test_new_document_in_incremental_run_is_not_auto_activated(
    ingest: Ingest, pack_copy: Path, db: Connection
) -> None:
    ingest(pack_copy)
    edit_pack(
        pack_copy,
        lambda recs, man: add_document(pack_copy, recs, man, doc_id="APX-NEW-1", version="1.0"),
    )
    ingest(pack_copy)
    assert (
        scalar(db, "SELECT lifecycle_state FROM document_versions WHERE document_id = 'APX-NEW-1'")
        == "pending"
    )


def test_same_version_with_different_content_is_rejected_not_applied(
    ingest: Ingest, pack_copy: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    ingest(pack_copy)
    original = scalar(
        db,
        "SELECT content_sha256 FROM document_versions WHERE document_id = :d AND version = '3.0'",
        d=POL,
    )
    objects_before = storage_state(storage)

    def mutate(recs: list[dict[str, Any]], man: dict[str, Any]) -> None:
        find(recs, POL, "3.0")["content"] += "\nQuietly edited thresholds."

    edit_pack(pack_copy, mutate)
    first = ingest(pack_copy)
    second = ingest(pack_copy)
    assert first.conflicts == second.conflicts == [(POL, "3.0")]
    assert first.exit_code == 2 and first.counts["changed"] == 1
    assert (
        scalar(
            db,
            "SELECT content_sha256 FROM document_versions WHERE document_id = :d AND version = '3.0'",
            d=POL,
        )
        == original
    )
    assert storage_state(storage) == objects_before  # the stored normalized text is untouched
    uri = f"local://documents/{POL}/v3.0/normalized.txt"
    assert "Quietly edited" not in storage.get(uri).decode("utf-8")
    assert events(db, "content_conflict") == 1  # identical finding is not re-logged every run
    detail = scalar(
        db, "SELECT detail->>'kind' FROM audit_events WHERE event_type='content_conflict'"
    )
    assert detail == "normalized"


def test_changed_original_file_under_same_version_is_rejected(
    ingest: Ingest, pack_copy: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    ingest(pack_copy)
    objects_before = storage_state(storage)
    versions_before = snapshot(db)["versions"]
    replace_original(
        pack_copy, "corpus/public/APX-HR-POL-003_Employee_Leave_Policy_v4_2.docx", b"x"
    )
    report = ingest(pack_copy)
    assert report.conflicts == [(LEAVE, "4.2")] and report.exit_code == 2
    assert snapshot(db)["versions"] == versions_before
    assert storage_state(storage) == objects_before
    assert scalar(
        db, "SELECT detail->>'kind' FROM audit_events WHERE event_type='content_conflict'"
    ) == ("original")


# --- metadata-only changes ----------------------------------------------------------------------


def test_title_change_is_metadata_only(
    ingest: Ingest, pack_copy: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    ingest(pack_copy)
    before = snapshot(db)
    objects_before = storage_state(storage)
    edit_pack(
        pack_copy,
        lambda recs, man: set_field(recs, man, LEAVE, "4.2", "title", "Leave Policy (renamed)"),
    )
    report = ingest(pack_copy)
    assert report.counts["metadata_changed"] == 1 and report.counts["changed"] == 0
    after = snapshot(db)
    assert (
        scalar(db, "SELECT title FROM document_versions WHERE document_id = :d", d=LEAVE)
        == "Leave Policy (renamed)"
    )
    assert after["chunks"] == before["chunks"]  # derived chunks untouched
    assert [v[CONTENT_SHA] for v in after["versions"]] == [
        v[CONTENT_SHA] for v in before["versions"]
    ]
    assert storage_state(storage) == objects_before  # stored objects untouched
    assert report.counts["objects_written"] == 0
    assert ingest(pack_copy).counts["unchanged"] == 8


def test_moving_the_original_inside_the_pack_is_not_a_change(
    ingest: Ingest, pack_copy: Path, db: Connection
) -> None:
    """The pack-relative path is provenance only; the managed copy is addressed by source_uri."""
    ingest(pack_copy)
    old = pack_copy / "corpus" / "public" / "APX-HR-POL-003_Employee_Leave_Policy_v4_2.docx"
    moved = pack_copy / "corpus" / "archived" / old.name
    moved.write_bytes(old.read_bytes())
    old.unlink()

    def mutate(recs: list[dict[str, Any]], man: dict[str, Any]) -> None:
        set_field(recs, man, LEAVE, "4.2", "source_path", f"corpus/archived/{old.name}")

    edit_pack(pack_copy, mutate)
    report = ingest(pack_copy)
    assert report.counts["unchanged"] == 8 and report.counts["metadata_changed"] == 0


def test_permission_change_is_applied_without_touching_chunks(
    ingest: Ingest, pack_copy: Path, db: Connection
) -> None:
    ingest(pack_copy)
    chunks_before = snapshot(db)["chunks"]

    def mutate(recs: list[dict[str, Any]], man: dict[str, Any]) -> None:
        set_field(recs, man, LEAVE, "4.2", "allowed_groups", ["hr_general"])
        set_field(recs, man, LEAVE, "4.2", "classification", "CONFIDENTIAL")

    edit_pack(pack_copy, mutate)
    report = ingest(pack_copy)
    assert report.counts["metadata_changed"] == 1
    assert rows(
        db,
        "SELECT g.group_name FROM document_version_groups g JOIN document_versions v USING (version_id) "
        "WHERE v.document_id = :d",
        d=LEAVE,
    ) == [("hr_general",)]
    assert (
        scalar(db, "SELECT classification FROM document_versions WHERE document_id = :d", d=LEAVE)
        == "CONFIDENTIAL"
    )
    assert snapshot(db)["chunks"] == chunks_before
    assert events(db, "metadata_updated") == 1


def test_status_change_to_retired_is_applied(
    ingest: Ingest, pack_copy: Path, db: Connection
) -> None:
    ingest(pack_copy)
    edit_pack(pack_copy, lambda recs, man: set_field(recs, man, LEAVE, "4.2", "status", "Retired"))
    ingest(pack_copy)
    assert rows(
        db,
        "SELECT source_status, lifecycle_state FROM document_versions WHERE document_id = :d",
        d=LEAVE,
    ) == [("Retired", "retired")]


def test_reactivating_a_retired_version_is_blocked(
    ingest: Ingest, pack_copy: Path, db: Connection
) -> None:
    ingest(pack_copy)
    edit_pack(pack_copy, lambda recs, man: set_field(recs, man, POL, "2.1", "status", "Current"))
    first = ingest(pack_copy)
    ingest(pack_copy)
    assert first.blocked_activations == [(POL, "2.1")]
    assert rows(
        db,
        "SELECT source_status, lifecycle_state FROM document_versions WHERE document_id = :d AND version = '2.1'",
        d=POL,
    ) == [("Retired", "retired")]
    assert events(db, "activation_blocked") == 1


def test_unknown_status_is_held_as_pending(ingest: Ingest, pack_copy: Path, db: Connection) -> None:
    ingest(pack_copy)
    edit_pack(pack_copy, lambda recs, man: set_field(recs, man, LEAVE, "4.2", "status", "Blessed"))
    report = ingest(pack_copy)
    assert report.unmapped_status == [(LEAVE, "4.2")]
    assert (
        scalar(db, "SELECT lifecycle_state FROM document_versions WHERE document_id = :d", d=LEAVE)
        == "pending"
    )


def test_entitlement_change_updates_acl_rows(
    ingest: Ingest, pack_copy: Path, db: Connection
) -> None:
    ingest(pack_copy)
    path = pack_copy / "access" / "entitlements.json"
    ent = json.loads(path.read_text(encoding="utf-8"))
    ent["document_overrides"][0]["deny_groups"].remove("procurement")
    path.write_text(json.dumps(ent), encoding="utf-8")
    rewrite_checksums(pack_copy)
    report = ingest(pack_copy)
    assert report.acl_changed
    assert {
        r[0]
        for r in rows(db, "SELECT group_name FROM acl_document_overrides WHERE effect = 'deny'")
    } == {"engineering"}
    assert events(db, "acl_updated") == 2  # seed + this change
    assert not ingest(pack_copy).acl_changed


# --- missing documents --------------------------------------------------------------------------


def test_missing_document_is_flagged_not_deleted_and_can_return(
    ingest: Ingest, pack_copy: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    ingest(pack_copy)
    chunks_before = snapshot(db)["chunks"]
    objects_before = storage_state(storage)
    saved = (
        (pack_copy / "normalized" / "corpus.jsonl").read_bytes(),
        (pack_copy / "manifest.json").read_bytes(),
    )

    def remove(recs: list[dict[str, Any]], man: dict[str, Any]) -> None:
        recs.remove(find(recs, LEAVE, "4.2"))
        man["documents"] = [d for d in man["documents"] if d["document_id"] != LEAVE]

    edit_pack(pack_copy, remove)
    first = ingest(pack_copy)
    second = ingest(pack_copy)
    assert first.missing == [(LEAVE, "4.2")] and second.missing == []  # reported once
    assert scalar(db, "SELECT count(*) FROM document_versions") == 8  # nothing deleted
    assert rows(
        db,
        "SELECT source_presence, lifecycle_state FROM document_versions WHERE document_id = :d",
        d=LEAVE,
    ) == [("missing", "active")]
    assert snapshot(db)["chunks"] == chunks_before
    assert storage_state(storage) == objects_before  # managed objects are kept
    assert events(db, "source_missing") == 1

    # put the original corpus and manifest back: the same version reappears unchanged
    corpus_path, manifest_path = saved
    (pack_copy / "normalized" / "corpus.jsonl").write_bytes(corpus_path)
    (pack_copy / "manifest.json").write_bytes(manifest_path)
    rewrite_checksums(pack_copy)
    restored = ingest(pack_copy)
    assert restored.counts["restored"] == 1 and restored.counts["new"] == 0
    assert (
        scalar(db, "SELECT source_presence FROM document_versions WHERE document_id = :d", d=LEAVE)
        == "present"
    )
    assert events(db, "source_restored") == 1
    assert storage_state(storage) == objects_before


# --- pack verification gates ------------------------------------------------------------------


def test_checksum_mismatch_blocks_ingestion_before_any_write(
    ingest: Ingest, pack_copy: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    corpus = pack_copy / "normalized" / "corpus.jsonl"
    corpus.write_text(corpus.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(IngestionBlocked) as err:
        ingest(pack_copy)
    assert "checksum mismatch: normalized/corpus.jsonl" in err.value.problems
    assert scalar(db, "SELECT count(*) FROM ingestion_jobs") == 0
    assert scalar(db, "SELECT count(*) FROM document_versions") == 0
    assert not storage.root.exists()


def test_corrupted_original_in_the_pack_blocks_ingestion(
    ingest: Ingest, pack_copy: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    target = pack_copy / "corpus" / "public" / "APX-LEGAL-MEM-027_Standard_Renewal_Review.pdf"
    target.write_bytes(target.read_bytes() + b"corrupt")  # checksums.sha256 is not updated
    with pytest.raises(IngestionBlocked) as err:
        ingest(pack_copy)
    assert any(
        p.startswith("checksum mismatch: corpus/public/APX-LEGAL-MEM-027")
        for p in err.value.problems
    )
    assert scalar(db, "SELECT count(*) FROM document_versions") == 0
    assert not storage.root.exists()


def test_missing_original_source_file_blocks_ingestion(
    ingest: Ingest, pack_copy: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    (pack_copy / "corpus" / "restricted" / "APX-HR-CASE-778_Investigation_Summary.pdf").unlink()
    with pytest.raises(IngestionBlocked) as err:
        ingest(pack_copy)
    assert any("missing" in p for p in err.value.problems)
    assert scalar(db, "SELECT count(*) FROM document_versions") == 0
    assert not storage.root.exists()


def test_schema_not_ready_is_reported(
    test_db_url: URL, data_dir: Path, storage: LocalDocumentStorage
) -> None:
    engine = make_engine(get_settings().sqlalchemy_url(database="postgres"))
    try:
        with pytest.raises(SchemaNotReady):
            run_ingestion(engine, data_dir, storage)
    finally:
        engine.dispose()
    assert not storage.root.exists()


# --- managed storage: integrity, repair and recovery --------------------------------------------


def test_verify_is_clean_after_ingestion(ingest: Ingest, data_dir: Path, verify: Verify) -> None:
    ingest(data_dir)
    checked, problems = verify()
    assert checked == 8 and problems == []


def test_missing_managed_object_is_restored_with_identical_bytes(
    ingest: Ingest,
    data_dir: Path,
    db: Connection,
    storage: LocalDocumentStorage,
    verify: Verify,
) -> None:
    ingest(data_dir)
    objects_before = storage_state(storage)
    uri = f"local://documents/{POL}/v3.0/original.docx"
    remove_object(storage, uri)
    assert [p.code for p in verify()[1]] == ["object_missing"]
    dry = ingest(data_dir, dry_run=True)
    assert dry.counts["objects_to_restore"] == 1 and not storage.exists(uri)  # dry run is read-only
    report = ingest(data_dir)
    assert report.counts["objects_restored"] == 1 and report.counts["unchanged"] == 8
    assert verify()[1] == []
    after = storage_state(storage)
    assert {k: v[0] for k, v in after.items()} == {k: v[0] for k, v in objects_before.items()}
    assert events(db, "storage_restored") == 1
    again = ingest(data_dir)
    assert again.counts["objects_restored"] == 0 and events(db, "storage_restored") == 1


def test_corrupted_managed_object_is_detected_and_never_overwritten(
    ingest: Ingest, data_dir: Path, storage: LocalDocumentStorage, verify: Verify
) -> None:
    ingest(data_dir)
    normalized = f"local://documents/{POL}/v3.0/normalized.txt"
    original = f"local://documents/{POL}/v2.1/original.pdf"
    corrupt_object(storage, normalized, b"tampered text")
    corrupt_object(storage, original, b"%PDF-tampered")
    codes = sorted((p.key[1], p.code) for p in verify()[1])
    assert codes == [("2.1", "original_hash_mismatch"), ("3.0", "normalized_hash_mismatch")]
    report = ingest(data_dir)  # ingestion does not "repair" what it cannot prove missing
    assert report.counts["objects_written"] == 0
    assert storage.get(normalized) == b"tampered text" and storage.get(original) == b"%PDF-tampered"
    assert len(verify()[1]) == 2


def test_tampered_chunk_offsets_are_detected(
    ingest: Ingest, data_dir: Path, db: Connection, verify: Verify
) -> None:
    ingest(data_dir)
    db.execute(
        text("UPDATE document_chunks SET char_end = char_end - 1 WHERE chunk_key = :k"),
        {"k": f"{POL}@3.0#0003"},
    )
    db.commit()
    problems = verify()[1]
    assert [(p.key, p.code) for p in problems] == [((POL, "3.0"), "chunk_offsets")]


def test_noncanonical_uri_update_is_rejected_by_the_database(
    ingest: Ingest, data_dir: Path, db: Connection, verify: Verify
) -> None:
    ingest(data_dir)
    # pointing one version at another version's object violates the canonical-URI check
    with pytest.raises(IntegrityError):
        db.execute(
            text(
                "UPDATE document_versions SET normalized_text_uri = "
                "'local://documents/APX-HR-POL-003/v4.2/normalized.txt' WHERE document_id = :d AND version = '3.0'"
            ),
            {"d": POL},
        )
    db.rollback()


def test_stray_object_blocks_only_that_version_until_resolved(
    ingest: Ingest, data_dir: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    uri = f"local://documents/{POL}/v3.0/normalized.txt"
    storage.put(uri, b"stray object from an earlier failed run")  # same key, different bytes
    report = ingest(data_dir)
    assert report.storage_problems == [((POL, "3.0"), "immutable_conflict")]
    assert report.exit_code == 2 and report.counts["new"] == 7
    assert storage.get(uri) == b"stray object from an earlier failed run"  # never overwritten
    assert rows(db, "SELECT version FROM document_versions WHERE document_id = :d", d=POL) == [
        ("2.1",)
    ]
    assert (
        scalar(db, "SELECT status FROM ingestion_jobs ORDER BY job_id DESC LIMIT 1") == "completed"
    )

    remove_object(storage, uri)  # an operator clears the stray object
    fixed = ingest(data_dir)
    assert fixed.counts["new"] == 1 and fixed.storage_problems == [] and fixed.exit_code == 0
    assert scalar(db, "SELECT count(*) FROM document_versions") == 8


def test_unstorable_version_key_is_reported_and_others_proceed(
    ingest: Ingest, pack_copy: Path, db: Connection, storage: LocalDocumentStorage
) -> None:
    ingest(pack_copy)
    edit_pack(
        pack_copy,
        lambda recs, man: add_document(pack_copy, recs, man, doc_id="APX-BAD-1", version="1/../2"),
    )
    edit_pack(
        pack_copy,
        lambda recs, man: add_document(pack_copy, recs, man, doc_id="APX-OK-1", version="1.0"),
    )
    report = ingest(pack_copy)
    assert report.storage_problems == [(("APX-BAD-1", "1/../2"), "invalid_key")]
    assert report.counts["new"] == 1 and report.exit_code == 2
    assert scalar(db, "SELECT count(*) FROM document_versions WHERE document_id = 'APX-BAD-1'") == 0
    assert scalar(db, "SELECT count(*) FROM document_versions WHERE document_id = 'APX-OK-1'") == 1
    assert not [p for p in storage.root.rglob("*") if "APX-BAD-1" in str(p)]


def test_database_failure_after_staging_is_recoverable(
    ingest: Ingest,
    data_dir: Path,
    db: Connection,
    storage: LocalDocumentStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(repository, "apply_acl", boom)
    with pytest.raises(RuntimeError):
        ingest(data_dir)
    assert scalar(db, "SELECT count(*) FROM document_versions") == 0  # database rolled back
    assert rows(db, "SELECT status FROM ingestion_jobs") == [("failed",)]
    orphaned = storage_state(storage)
    assert len(orphaned) == 16  # but the (immutable) objects were already written
    monkeypatch.undo()

    report = ingest(data_dir)  # a rerun finds identical objects and completes
    assert report.counts["new"] == 8 and report.counts["objects_written"] == 0
    assert storage_state(storage) == orphaned  # nothing was rewritten
    assert scalar(db, "SELECT count(*) FROM document_versions") == 8
    assert rows(db, "SELECT status FROM ingestion_jobs ORDER BY job_id") == [
        ("failed",),
        ("completed",),
    ]


def test_chunking_failure_marks_version_failed_and_is_retried(
    ingest: Ingest,
    data_dir: Path,
    db: Connection,
    storage: LocalDocumentStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(content: str) -> None:
        raise ChunkingError("nope")

    monkeypatch.setattr(runner, "chunk_content", boom)
    report = ingest(data_dir)
    assert len(report.chunking_failed) == 8
    assert {r[0] for r in rows(db, "SELECT ingestion_status FROM document_versions")} == {"failed"}
    assert scalar(db, "SELECT count(*) FROM document_chunks") == 0
    assert events(db, "chunking_failed") == 8
    assert len(storage_state(storage)) == 16  # the text itself was stored fine
    again = ingest(data_dir)  # still failing: reported again, audit not duplicated
    assert len(again.chunking_failed) == 8 and again.counts["retried"] == 8
    assert events(db, "chunking_failed") == 8

    monkeypatch.undo()
    fixed = ingest(data_dir)  # unchanged documents are retried because they are not 'indexed'
    assert fixed.counts["retried"] == 8 and fixed.chunking_failed == []
    assert {r[0] for r in rows(db, "SELECT ingestion_status FROM document_versions")} == {"indexed"}
    assert scalar(db, "SELECT count(*) FROM document_chunks") >= 8
    assert events(db, "rechunked") == 8
    assert ingest(data_dir).counts["retried"] == 0


# --- retryable embedding step (Phase 2 hook) ----------------------------------------------------


def test_pending_embedding_chunks_lists_what_still_needs_embedding(
    ingest: Ingest, data_dir: Path, db: Connection
) -> None:
    ingest(data_dir)
    total = scalar(db, "SELECT count(*) FROM document_chunks")
    pending = repository.pending_embedding_chunks(db, limit=1000)
    assert len(pending) == total
    chunk_id = pending[0][0]
    db.execute(
        text(
            "UPDATE document_chunks SET embedding = CAST(:v AS vector), embedding_status = 'embedded', "
            "embedding_model = 'test-model', embedded_content_sha256 = content_sha256 WHERE chunk_id = :c"
        ),
        {"v": "[" + ",".join(["0.1"] * 384) + "]", "c": chunk_id},
    )
    db.commit()
    assert chunk_id not in {c for c, _ in repository.pending_embedding_chunks(db, limit=1000)}
    failed_id = pending[1][0]
    db.execute(
        text("UPDATE document_chunks SET embedding_status = 'failed' WHERE chunk_id = :c"),
        {"c": failed_id},
    )
    db.commit()
    # a failed embedding stays in the queue so the step can be retried
    assert failed_id in {c for c, _ in repository.pending_embedding_chunks(db, limit=1000)}
    assert ingest(data_dir).counts["unchanged"] == 8  # embedding state does not disturb ingestion


# --- database-level integrity ------------------------------------------------------------------

VERSION_INSERT = """
INSERT INTO document_versions
  (document_id, version, title, source_status, lifecycle_state, effective_date, classification,
   source_uri, normalized_text_uri, original_sha256, content_sha256, metadata_sha256)
VALUES (:d, :v, 't', 'Current', 'active', '2026-01-01', 'INTERNAL', :s, :n,
        repeat('c', 64), repeat('a', 64), repeat('b', 64))
"""


def _insert_version(
    db: Connection,
    doc: str = "D-1",
    version: str = "1.0",
    source_uri: str | None = None,
    normalized_uri: str | None = None,
) -> None:
    db.execute(
        text("INSERT INTO documents (document_id) VALUES (:d) ON CONFLICT DO NOTHING"), {"d": doc}
    )
    db.execute(
        text(VERSION_INSERT),
        {
            "d": doc,
            "v": version,
            "s": source_uri or f"local://documents/{doc}/v{version}/original.pdf",
            "n": normalized_uri or f"local://documents/{doc}/v{version}/normalized.txt",
        },
    )


def test_duplicate_document_version_rejected_but_other_versions_allowed(db: Connection) -> None:
    _insert_version(db, "D-1", "1.0")
    _insert_version(db, "D-1", "2.0")
    with pytest.raises(IntegrityError):
        _insert_version(db, "D-1", "1.0")


@pytest.mark.parametrize(
    "bad_source",
    [
        "local://documents/D-1/v1.0/../../x/original.pdf",
        "local://documents/D-1/v1.0/original.pdf/extra",
        "file:///etc/passwd",
        "/etc/passwd",
        "C:/Windows/x.pdf",
        "documents/D-1/v1.0/original.pdf",
        "local://documents/OTHER/v1.0/original.pdf",  # wrong document
        "local://documents/D-1/v9.9/original.pdf",  # wrong version
        "local://documents/D-1/v1.0/original",  # no extension
        "local://documents/D-1/v1.0/original.PDF",  # extension must be lowercase
        "local://documents/D-1/v1.0/normalized.txt",  # wrong object kind
    ],
)
def test_source_uri_must_be_canonical_for_the_version(db: Connection, bad_source: str) -> None:
    with pytest.raises(IntegrityError):
        _insert_version(db, source_uri=bad_source)


def test_normalized_uri_must_be_canonical_and_uris_unique(db: Connection) -> None:
    with pytest.raises(IntegrityError), db.begin_nested():
        _insert_version(db, normalized_uri="local://documents/D-1/v1.0/other.txt")
    _insert_version(db, "D-1", "1.0")
    # two versions cannot share an object: the canonical form already ties a URI to its version
    with pytest.raises(IntegrityError), db.begin_nested():
        _insert_version(db, "D-1", "2.0", source_uri="local://documents/D-1/v1.0/original.pdf")


def test_original_sha256_must_be_hex(db: Connection) -> None:
    db.execute(text("INSERT INTO documents (document_id) VALUES ('D-1')"))
    with pytest.raises(IntegrityError):
        db.execute(
            text(VERSION_INSERT.replace("repeat('c', 64)", "'not-a-hash'")),
            {
                "d": "D-1",
                "v": "1.0",
                "s": "local://documents/D-1/v1.0/original.pdf",
                "n": "local://documents/D-1/v1.0/normalized.txt",
            },
        )


def test_version_identity_hashes_and_uris_are_immutable_but_metadata_can_change(
    db: Connection,
) -> None:
    _insert_version(db)
    db.execute(text("UPDATE document_versions SET title = 'renamed'"))  # allowed
    db.execute(text("UPDATE document_versions SET ingestion_status = 'failed'"))  # allowed
    for statement in (
        "UPDATE document_versions SET version = '9.9'",
        "UPDATE document_versions SET content_sha256 = repeat('c', 64)",
        "UPDATE document_versions SET original_sha256 = repeat('d', 64)",
        "UPDATE document_versions SET source_uri = 'local://documents/D-1/v1.0/original.docx'",
        "DELETE FROM document_versions",
    ):
        with pytest.raises(IntegrityError):
            db.execute(text(statement))
        db.rollback()
        _insert_version(db)


def test_override_cannot_hold_a_group_as_both_allow_and_deny(db: Connection) -> None:
    db.execute(text("INSERT INTO documents (document_id) VALUES ('D-1')"))
    insert = (
        "INSERT INTO acl_document_overrides (document_id, group_name, effect, provenance) "
        "VALUES ('D-1', 'g', :e, 'supplied_manifest')"
    )
    db.execute(text(insert), {"e": "allow"})
    with pytest.raises(IntegrityError):
        db.execute(text(insert), {"e": "deny"})


def test_embedding_column_is_384_dimensional_and_status_consistent(
    ingest: Ingest, data_dir: Path, db: Connection
) -> None:
    ingest(data_dir)
    chunk_id = scalar(db, "SELECT min(chunk_id) FROM document_chunks")
    update = (
        "UPDATE document_chunks SET embedding = CAST(:v AS vector), embedding_status = 'embedded', "
        "embedding_model = 'test-model', embedded_content_sha256 = content_sha256 "
        "WHERE chunk_id = :c"
    )
    with pytest.raises(DBAPIError):  # wrong dimension
        db.execute(text(update), {"v": "[" + ",".join(["0.1"] * 3) + "]", "c": chunk_id})
    db.rollback()
    db.execute(text(update), {"v": "[" + ",".join(["0.1"] * 384) + "]", "c": chunk_id})
    db.commit()
    with pytest.raises(IntegrityError):  # 'embedded' without a vector
        db.execute(
            text("UPDATE document_chunks SET embedding = NULL WHERE chunk_id = :c"), {"c": chunk_id}
        )


def test_audit_events_are_append_only(ingest: Ingest, data_dir: Path, db: Connection) -> None:
    ingest(data_dir)
    for statement in ("UPDATE audit_events SET detail = '{}'", "DELETE FROM audit_events"):
        with pytest.raises(IntegrityError):
            db.execute(text(statement))
        db.rollback()


def test_audit_events_do_not_contain_document_text(
    ingest: Ingest, data_dir: Path, db: Connection
) -> None:
    ingest(data_dir)
    blob = " ".join(r[0] for r in rows(db, "SELECT detail::text FROM audit_events"))
    for rec in load_corpus(data_dir):
        assert rec.content[:80] not in blob
    assert "Samir" not in blob and "E-8841" not in blob
