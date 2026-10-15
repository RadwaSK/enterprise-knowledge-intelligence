"""Staged migration (0001 -> 0002 -> backfill -> 0003) of a database that already holds the
pre-refactor data: preservation, safety gates, resumability and downgrade."""

import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, text
from sqlalchemy.engine import URL

from app.db import alembic_config, make_engine
from app.hashing import sha256_file, sha256_text
from app.ingestion.models import metadata_hash
from app.ingestion.runner import run_ingestion
from app.storage import LocalDocumentStorage, backfill
from app.storage.backfill import BackfillBlocked, BackfillNotApplicable, run_backfill
from app.storage.integrity import verify_storage
from tests.legacy import seed_legacy
from tests.packtools import edit_pack, set_field

POL = "APX-PROC-POL-014"
LEAVE = "APX-HR-POL-003"

STATE_QUERIES = {
    "documents": "SELECT document_id, first_seen_job_id, created_at FROM documents ORDER BY 1",
    "versions": (
        "SELECT version_id, document_id, version, title, source_status, lifecycle_state, "
        "effective_date, classification, content_sha256, ingestion_status, source_presence, "
        "first_seen_job_id, created_at FROM document_versions ORDER BY 1"
    ),
    "chunks": (
        "SELECT chunk_id, chunk_key, version_id, ordinal, chunk_type, section_label, char_start, "
        "char_end, content, content_sha256, embedding_status, (embedding IS NULL) "
        "FROM document_chunks ORDER BY 1"
    ),
    "groups": "SELECT version_id, group_name, provenance FROM document_version_groups ORDER BY 1, 2",
    "rules": "SELECT rule_id, classification, group_name, provenance FROM acl_classification_rules ORDER BY 1, 3",
    "overrides": "SELECT document_id, group_name, effect, provenance FROM acl_document_overrides ORDER BY 1, 2",
    "policy": "SELECT policy_id, default_rule, schema_version, source_sha256, provenance FROM acl_policy",
    "jobs": (
        "SELECT job_id, mode, status, started_at, finished_at, corpus_sha256, entitlements_sha256, "
        "pack_checksums_verified, summary FROM ingestion_jobs ORDER BY 1"
    ),
}
AUDIT_QUERY = (
    "SELECT event_id, occurred_at, job_id, event_type, document_id, version, detail "
    "FROM audit_events WHERE event_type <> 'storage_backfilled' ORDER BY 1"
)


@dataclass
class Legacy:
    url: URL
    engine: Engine
    config: Config
    storage: LocalDocumentStorage
    data: Path

    def revision(self) -> str:
        with self.engine.connect() as conn:
            return str(conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one())

    def backfill(self, **kwargs: Any) -> backfill.BackfillReport:
        return run_backfill(self.engine, self.storage, self.data, **kwargs)

    def columns(self) -> set[str]:
        with self.engine.connect() as conn:
            return {
                r[0]
                for r in conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name = 'document_versions'"
                    )
                )
            }

    def state(self) -> dict[str, list[list[Any]]]:
        with self.engine.connect() as conn:
            out = {
                name: [[str(v) for v in row] for row in conn.execute(text(sql))]
                for name, sql in STATE_QUERIES.items()
            }
            out["audit"] = [[str(v) for v in row] for row in conn.execute(text(AUDIT_QUERY))]
            return out


@pytest.fixture
def legacy(
    migration_db: Callable[[], URL], pack_copy: Path, storage: LocalDocumentStorage
) -> Iterator[Legacy]:
    """A database at revision 0001 holding all eight supplied documents (the pre-refactor shape)."""
    url = migration_db()
    config = alembic_config(url, storage_dir=storage.root)
    command.upgrade(config, "0001")
    engine = make_engine(url)
    with engine.connect() as conn:
        seed_legacy(conn, pack_copy)
    yield Legacy(url, engine, config, storage, pack_copy)
    engine.dispose()


def _corrupt(storage: LocalDocumentStorage, uri: str, data: bytes) -> None:
    path = storage.resolve(uri)
    path.chmod(stat.S_IWRITE | stat.S_IREAD)
    path.write_bytes(data)


def _tamper_db_content(engine: Engine, version: str) -> None:
    """Change legacy `content` behind the immutability trigger, as a bad manual edit would."""
    with engine.begin() as conn:
        conn.execute(
            text("ALTER TABLE document_versions DISABLE TRIGGER trg_document_versions_immutable")
        )
        conn.execute(
            text("UPDATE document_versions SET content = content || ' edited' WHERE version = :v"),
            {"v": version},
        )
        conn.execute(
            text("ALTER TABLE document_versions ENABLE TRIGGER trg_document_versions_immutable")
        )


def _storage_files(storage: LocalDocumentStorage) -> dict[str, str]:
    root = storage.root / "documents"
    if not root.exists():
        return {}
    return {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


# --- the happy path -----------------------------------------------------------------------------


def test_legacy_fixture_matches_the_real_pre_refactor_shape(legacy: Legacy) -> None:
    assert legacy.revision() == "0001"
    assert {"content", "source_path", "metadata_provenance", "chunker_version"} <= legacy.columns()
    with legacy.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM document_versions")).scalar_one() == 8
        assert conn.execute(text("SELECT count(*) FROM document_chunks")).scalar_one() == 45


def test_staged_migration_preserves_all_existing_data(legacy: Legacy) -> None:
    before = legacy.state()
    assert len(before["versions"]) == 8 and len(before["chunks"]) == 45

    command.upgrade(legacy.config, "0002")
    assert legacy.revision() == "0002"
    report = legacy.backfill()
    assert (report.to_backfill, report.backfilled, report.objects_written) == (8, 8, 16)
    assert report.problems == [] and report.verified_versions == 8
    command.upgrade(legacy.config, "0003")
    assert legacy.revision() == "0003"

    after = legacy.state()
    for name in before:
        assert after[name] == before[name], f"{name} changed during migration"
    assert not legacy.columns() & {
        "content",
        "source_path",
        "metadata_provenance",
        "chunker_version",
    }
    assert {"source_uri", "normalized_text_uri", "original_sha256"} <= legacy.columns()

    with legacy.engine.connect() as conn:
        checked, problems = verify_storage(conn, legacy.storage)
        assert (checked, problems) == (8, [])
        # metadata hash recomputed with the new field set; origin recorded for provenance
        groups = {
            r[0]: [
                g
                for (g,) in conn.execute(
                    text(
                        "SELECT group_name FROM document_version_groups WHERE version_id = :v ORDER BY 1"
                    ),
                    {"v": r[0]},
                )
            ]
            for r in conn.execute(text("SELECT version_id FROM document_versions"))
        }
        for r in conn.execute(
            text(
                "SELECT version_id, title, source_status, effective_date::text, classification, "
                "metadata_sha256 FROM document_versions"
            )
        ):
            expected = metadata_hash(
                {
                    "title": r[1],
                    "source_status": r[2],
                    "effective_date": r[3],
                    "classification": r[4],
                    "allowed_groups": groups[r[0]],
                }
            )
            assert r[5].strip() == expected
        origins = {
            tuple(r)
            for r in conn.execute(
                text(
                    "SELECT document_id, version, detail->>'origin_path' FROM audit_events "
                    "WHERE event_type = 'storage_backfilled'"
                )
            )
        }
    assert len(origins) == 8
    assert (POL, "3.0", "corpus/public/APX-PROC-POL-014_Vendor_Approval_Policy_v3.docx") in origins
    assert (
        POL,
        "2.1",
        "corpus/archived/APX-PROC-POL-014_Vendor_Approval_Policy_v2_1_RETIRED.pdf",
    ) in origins


def test_migrated_database_continues_with_normal_ingestion(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    legacy.backfill()
    command.upgrade(legacy.config, "0003")
    command.upgrade(legacy.config, "head")  # 0004: default deny is code, no policy table
    objects = _storage_files(legacy.storage)
    report = run_ingestion(legacy.engine, legacy.data, legacy.storage)
    assert report.mode == "incremental" and report.exit_code == 0
    assert report.counts["unchanged"] == 8 and report.counts["new"] == 0
    assert report.counts["objects_written"] == 0 and not report.acl_changed
    assert _storage_files(legacy.storage) == objects
    # an update under the same version label is still rejected after migration
    edit_pack(legacy.data, lambda recs, man: set_field(recs, man, LEAVE, "4.2", "title", "Renamed"))
    assert run_ingestion(legacy.engine, legacy.data, legacy.storage).counts["metadata_changed"] == 1


def test_backfilled_objects_are_the_exact_source_bytes(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    legacy.backfill()
    with legacy.engine.connect() as conn:
        for doc, ver, path, content, src_uri, norm_uri, osha in conn.execute(
            text(
                "SELECT document_id, version, source_path, content, source_uri, "
                "normalized_text_uri, original_sha256 FROM document_versions"
            )
        ):
            assert legacy.storage.get(src_uri) == (legacy.data / path).read_bytes()
            assert legacy.storage.get(norm_uri) == content.encode("utf-8")
            assert osha.strip() == sha256_file(legacy.data / path)
            assert src_uri.startswith(f"local://documents/{doc}/v{ver}/original.")


# --- safety gates before the legacy columns are dropped ------------------------------------------


def test_upgrade_to_head_without_backfill_is_refused_and_keeps_all_data(legacy: Legacy) -> None:
    before = legacy.state()
    with pytest.raises(RuntimeError, match="not_backfilled"):
        command.upgrade(legacy.config, "0003")
    assert legacy.revision() == "0002"  # 0002 stays applied so the backfill can run
    assert {"content", "source_path"} <= legacy.columns()
    assert legacy.state() == before
    legacy.backfill()
    command.upgrade(legacy.config, "0003")
    assert legacy.revision() == "0003"


def test_gate_refuses_when_a_stored_object_is_corrupted(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    legacy.backfill()
    uri = f"local://documents/{POL}/v3.0/normalized.txt"
    good = legacy.storage.get(uri)
    _corrupt(legacy.storage, uri, b"corrupted")
    with pytest.raises(RuntimeError, match="normalized_hash_mismatch"):
        command.upgrade(legacy.config, "0003")
    assert "content" in legacy.columns() and legacy.revision() == "0002"
    _corrupt(legacy.storage, uri, good)
    command.upgrade(legacy.config, "0003")


def test_gate_refuses_when_an_object_is_missing(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    legacy.backfill()
    path = legacy.storage.resolve(f"local://documents/{LEAVE}/v4.2/original.docx")
    path.chmod(stat.S_IWRITE | stat.S_IREAD)
    path.unlink()
    with pytest.raises(RuntimeError, match="object_missing"):
        command.upgrade(legacy.config, "0003")
    assert "content" in legacy.columns()
    assert legacy.backfill().problems  # backfill itself reports it, it never silently skips


def test_gate_refuses_when_database_text_differs_from_storage(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    legacy.backfill()
    _tamper_db_content(legacy.engine, "4.2")
    with pytest.raises(RuntimeError, match="db_content_mismatch"):
        command.upgrade(legacy.config, "0003")
    assert "content" in legacy.columns()


def test_gate_refuses_when_chunk_offsets_do_not_match_the_stored_text(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    legacy.backfill()
    with legacy.engine.begin() as conn:
        conn.execute(
            text("UPDATE document_chunks SET char_start = char_start + 1 WHERE chunk_key = :k"),
            {"k": f"{POL}@3.0#0002"},
        )
    with pytest.raises(RuntimeError, match="chunk_offsets"):
        command.upgrade(legacy.config, "0003")
    assert "content" in legacy.columns()


# --- backfill pre-flight: nothing is written when anything is ambiguous --------------------------


def _assert_nothing_written(legacy: Legacy) -> None:
    assert not (legacy.storage.root / "documents").exists()
    with legacy.engine.connect() as conn:
        assert (
            conn.execute(
                text("SELECT count(*) FROM document_versions WHERE source_uri IS NOT NULL")
            ).scalar_one()
            == 0
        )
        assert (
            conn.execute(
                text("SELECT count(*) FROM audit_events WHERE event_type = 'storage_backfilled'")
            ).scalar_one()
            == 0
        )


def test_backfill_blocks_when_an_original_file_is_missing(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    (legacy.data / "corpus" / "restricted" / "APX-HR-CASE-778_Investigation_Summary.pdf").unlink()
    with pytest.raises(BackfillBlocked) as err:
        legacy.backfill()
    assert any("missing" in p for p in err.value.problems)
    _assert_nothing_written(legacy)


def test_backfill_blocks_when_the_pack_checksums_do_not_verify(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    target = legacy.data / "corpus" / "public" / "APX-LEGAL-MEM-027_Standard_Renewal_Review.pdf"
    target.write_bytes(target.read_bytes() + b"x")
    with pytest.raises(BackfillBlocked) as err:
        legacy.backfill()
    assert any(p.startswith("checksum mismatch") for p in err.value.problems)
    _assert_nothing_written(legacy)


def test_backfill_blocks_when_manifest_does_not_confirm_the_stored_path(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    old = legacy.data / "corpus" / "public" / "APX-HR-POL-003_Employee_Leave_Policy_v4_2.docx"
    moved = legacy.data / "corpus" / "archived" / old.name
    moved.write_bytes(old.read_bytes())
    edit_pack(
        legacy.data,
        lambda recs, man: set_field(
            recs, man, LEAVE, "4.2", "source_path", f"corpus/archived/{old.name}"
        ),
    )
    with pytest.raises(BackfillBlocked) as err:
        legacy.backfill()  # the DB still says corpus/public/...: ambiguous, so refuse to guess
    assert any("not confirmed by manifest.json" in p for p in err.value.problems)
    _assert_nothing_written(legacy)


def test_backfill_blocks_when_stored_text_does_not_match_its_hash(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    _tamper_db_content(legacy.engine, "2.1")
    with pytest.raises(BackfillBlocked) as err:
        legacy.backfill()
    assert any("does not match its content_sha256" in p for p in err.value.problems)
    _assert_nothing_written(legacy)


def test_backfill_blocks_when_a_different_object_already_exists(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    uri = f"local://documents/{POL}/v3.0/original.docx"
    legacy.storage.put(uri, b"unrelated object")
    with pytest.raises(BackfillBlocked) as err:
        legacy.backfill()
    assert any("different object already exists" in p for p in err.value.problems)
    assert legacy.storage.get(uri) == b"unrelated object"
    with legacy.engine.connect() as conn:
        assert (
            conn.execute(
                text("SELECT count(*) FROM document_versions WHERE source_uri IS NOT NULL")
            ).scalar_one()
            == 0
        )
    assert list(_storage_files(legacy.storage)) == [f"{POL}/v3.0/original.docx"]


def test_backfill_requires_the_expand_migration(legacy: Legacy) -> None:
    with pytest.raises(BackfillNotApplicable, match="0002"):
        legacy.backfill()
    assert not (legacy.storage.root / "documents").exists()


def test_dry_run_backfill_writes_nothing(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    report = legacy.backfill(dry_run=True)
    assert report.dry_run and report.to_backfill == 8 and report.backfilled == 0
    _assert_nothing_written(legacy)


# --- resumability and idempotence ----------------------------------------------------------------


def test_backfill_is_idempotent(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    legacy.backfill()
    objects = _storage_files(legacy.storage)
    again = legacy.backfill()
    assert (again.to_backfill, again.backfilled, again.objects_written) == (0, 0, 0)
    assert again.problems == [] and _storage_files(legacy.storage) == objects
    with legacy.engine.connect() as conn:
        assert (
            conn.execute(
                text("SELECT count(*) FROM audit_events WHERE event_type = 'storage_backfilled'")
            ).scalar_one()
            == 8
        )


@pytest.mark.parametrize("crash_after_writing_objects", [False, True])
def test_interrupted_backfill_resumes_without_duplicates(
    legacy: Legacy, monkeypatch: pytest.MonkeyPatch, crash_after_writing_objects: bool
) -> None:
    command.upgrade(legacy.config, "0002")
    real = backfill._backfill_one
    calls = {"n": 0}

    def flaky(conn: Connection, storage: LocalDocumentStorage, item: Any) -> int:
        calls["n"] += 1
        if calls["n"] == 4:
            if crash_after_writing_objects:
                real(conn, storage, item)  # objects written, DB update never committed
            raise RuntimeError("simulated crash")
        return real(conn, storage, item)

    monkeypatch.setattr(backfill, "_backfill_one", flaky)
    with pytest.raises(RuntimeError, match="simulated crash"):
        legacy.backfill()
    with legacy.engine.connect() as conn:
        done = conn.execute(
            text("SELECT count(*) FROM document_versions WHERE source_uri IS NOT NULL")
        ).scalar_one()
    assert done == 3  # committed one version at a time
    written_before_resume = len(_storage_files(legacy.storage))
    assert written_before_resume == (8 if crash_after_writing_objects else 6)

    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="not_backfilled"):  # the gate still refuses
        command.upgrade(legacy.config, "0003")
    report = legacy.backfill()  # resume
    assert report.to_backfill == 5 and report.backfilled == 5 and report.problems == []
    assert len(_storage_files(legacy.storage)) == 16
    with legacy.engine.connect() as conn:
        assert (
            conn.execute(
                text("SELECT count(*) FROM audit_events WHERE event_type = 'storage_backfilled'")
            ).scalar_one()
            == 8
        )
        assert conn.execute(text("SELECT count(*) FROM document_versions")).scalar_one() == 8
    command.upgrade(legacy.config, "0003")
    assert legacy.revision() == "0003"


# --- downgrade ----------------------------------------------------------------------------------


def test_downgrade_restores_legacy_columns_from_storage_and_audit_history(legacy: Legacy) -> None:
    originals = {}
    with legacy.engine.connect() as conn:
        for r in conn.execute(
            text("SELECT document_id, version, content, source_path FROM document_versions")
        ):
            originals[(r[0], r[1])] = (r[2], r[3])
    before = legacy.state()

    command.upgrade(legacy.config, "0002")
    legacy.backfill()
    command.upgrade(legacy.config, "0003")
    command.downgrade(legacy.config, "0002")
    assert legacy.revision() == "0002"
    with legacy.engine.connect() as conn:
        restored = {
            (r[0], r[1]): (r[2], r[3], r[4], r[5])
            for r in conn.execute(
                text(
                    "SELECT document_id, version, content, source_path, metadata_provenance, chunker_version "
                    "FROM document_versions"
                )
            )
        }
    for key, (content, source_path) in originals.items():
        assert restored[key] == (content, source_path, "normalized_corpus", 1)
    assert legacy.state() == before

    command.upgrade(legacy.config, "0003")  # and forward again
    assert legacy.revision() == "0003"
    command.downgrade(legacy.config, "0001")  # all the way back, data intact
    assert legacy.revision() == "0001"
    assert not legacy.columns() & {"source_uri", "normalized_text_uri", "original_sha256"}
    assert legacy.state()["versions"] == before["versions"]
    assert legacy.state()["chunks"] == before["chunks"]
    # rolling forward again reuses the (identical, immutable) stored objects
    command.upgrade(legacy.config, "0002")
    objects = _storage_files(legacy.storage)
    report = legacy.backfill()
    assert report.backfilled == 8 and report.objects_written == 0
    assert _storage_files(legacy.storage) == objects


def test_downgrade_is_refused_when_storage_is_damaged(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    legacy.backfill()
    command.upgrade(legacy.config, "0003")
    _corrupt(legacy.storage, f"local://documents/{POL}/v2.1/normalized.txt", b"damaged")
    with pytest.raises(RuntimeError, match="normalized_hash_mismatch"):
        command.downgrade(legacy.config, "0002")
    assert legacy.revision() == "0003"  # unchanged; nothing half-restored
    assert "content" not in legacy.columns()


def test_content_hash_in_database_matches_stored_text_for_every_version(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    legacy.backfill()
    command.upgrade(legacy.config, "0003")
    with legacy.engine.connect() as conn:
        for uri, sha in conn.execute(
            text("SELECT normalized_text_uri, content_sha256 FROM document_versions")
        ):
            assert sha256_text(legacy.storage.get(uri).decode("utf-8")) == sha.strip()


# --- 0004: default deny lives in code; the policy and relationship tables are removed -----------------


def _to_0003(legacy: Legacy) -> None:
    command.upgrade(legacy.config, "0002")
    legacy.backfill()
    command.upgrade(legacy.config, "0003")


def _tables(legacy: Legacy) -> set[str]:
    with legacy.engine.connect() as conn:
        return {
            r[0]
            for r in conn.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            )
        }


def test_0004_removes_only_the_two_tables_and_keeps_every_row_elsewhere(legacy: Legacy) -> None:
    _to_0003(legacy)
    before = legacy.state()
    assert {"acl_policy", "document_relationships"} <= _tables(legacy)
    command.upgrade(legacy.config, "0004")
    assert legacy.revision() == "0004"
    tables = _tables(legacy)
    assert not {"acl_policy", "document_relationships"} & tables
    assert {
        "documents",
        "document_versions",
        "document_chunks",
        "acl_classification_rules",
        "acl_document_overrides",
        "document_version_groups",
        "audit_events",
        "ingestion_jobs",
    } <= tables
    with legacy.engine.connect() as conn:
        counts = {
            name: conn.execute(text(f"SELECT count(*) FROM {name}")).scalar_one()  # noqa: S608
            for name in (
                "documents",
                "document_versions",
                "document_chunks",
                "audit_events",
                "document_version_groups",
                "acl_classification_rules",
                "acl_document_overrides",
            )
        }
    assert counts["document_versions"] == 8 and counts["documents"] == 7
    assert counts["document_chunks"] == len(before["chunks"])
    assert counts["document_version_groups"] == len(before["groups"])
    assert counts["acl_classification_rules"] == len(before["rules"])
    assert counts["acl_document_overrides"] == len(before["overrides"])
    assert counts["audit_events"] >= len(before["audit"])


def test_0004_refuses_to_discard_relationship_rows(legacy: Legacy) -> None:
    _to_0003(legacy)
    with legacy.engine.begin() as conn:
        ids = [
            r[0]
            for r in conn.execute(
                text("SELECT version_id FROM document_versions ORDER BY 1 LIMIT 2")
            )
        ]
        conn.execute(
            text(
                "INSERT INTO document_relationships (from_version_id, to_version_id, relation_type, provenance) "
                "VALUES (:a, :b, 'supersedes', 'supplied_manifest')"
            ),
            {"a": ids[0], "b": ids[1]},
        )
    with pytest.raises(Exception, match="relationship rows exist"):
        command.upgrade(legacy.config, "0004")
    assert legacy.revision() == "0003" and "document_relationships" in _tables(legacy)
    with legacy.engine.begin() as conn:
        conn.execute(text("DELETE FROM document_relationships"))
    # a non-deny policy cannot even be stored (CHECK constraint), so the migration's own guard
    # is defence in depth; with the rows removed the migration proceeds
    with (
        pytest.raises(Exception, match="acl_policy_default_rule_check"),
        legacy.engine.begin() as conn,
    ):
        conn.execute(text("UPDATE acl_policy SET default_rule = 'allow'"))
    command.upgrade(legacy.config, "0004")
    assert legacy.revision() == "0004"


def test_0004_downgrade_restores_empty_tables_and_can_be_upgraded_again(legacy: Legacy) -> None:
    _to_0003(legacy)
    command.upgrade(legacy.config, "0004")
    command.downgrade(legacy.config, "0003")
    assert legacy.revision() == "0003" and {"acl_policy", "document_relationships"} <= _tables(
        legacy
    )
    with legacy.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM acl_policy")).scalar_one() == 0
        assert conn.execute(text("SELECT count(*) FROM document_relationships")).scalar_one() == 0
        assert conn.execute(text("SELECT count(*) FROM document_versions")).scalar_one() == 8
    command.upgrade(legacy.config, "0004")
    assert legacy.revision() == "0004"
