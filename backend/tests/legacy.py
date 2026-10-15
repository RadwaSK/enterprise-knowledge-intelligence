"""Builds a database in the pre-refactor shape (revision 0001) the way the original Phase 1
ingestion populated it, so migration/backfill tests run against realistic legacy data."""

import json
from pathlib import Path

from sqlalchemy import Connection, text

from app.chunking import chunk_content
from app.datapack import load_corpus, load_entitlements
from app.hashing import sha256_file, sha256_json, sha256_text
from app.ingestion import repository as repo
from app.ingestion.planner import plan_acl

LEGACY_METADATA_FIELDS = (
    "title",
    "source_status",
    "effective_date",
    "classification",
    "source_path",
    "allowed_groups",
)
LIFECYCLE = {"Current": "active", "Active": "active", "Active advisory": "active"}


def _lifecycle(status: str) -> str:
    return LIFECYCLE.get(status) or {"Retired": "retired", "Unverified": "unverified"}.get(
        status, "active"
    )


def seed_legacy(conn: Connection, data_dir: Path) -> None:
    """Insert every supplied document using the revision-0001 column set."""
    entitlements = load_entitlements(data_dir)
    entitlements_sha = sha256_file(data_dir / "access" / "entitlements.json")
    job_id = conn.execute(
        text(
            "INSERT INTO ingestion_jobs (mode, status, corpus_sha256, entitlements_sha256, "
            "pack_checksums_verified) VALUES ('seed', 'completed', :c, :e, true) RETURNING job_id"
        ),
        {"c": sha256_file(data_dir / "normalized" / "corpus.jsonl"), "e": entitlements_sha},
    ).scalar_one()
    for record in load_corpus(data_dir):
        key = (record.document_id, record.version)
        metadata = {
            "title": record.title,
            "source_status": record.status,
            "effective_date": record.effective_date,
            "classification": record.classification,
            "source_path": record.source_path,
            "allowed_groups": sorted(set(record.allowed_groups)),
        }
        conn.execute(
            text(
                "INSERT INTO documents (document_id, first_seen_job_id) VALUES (:d, :j) "
                "ON CONFLICT DO NOTHING"
            ),
            {"d": record.document_id, "j": job_id},
        )
        version_id = conn.execute(
            text(
                """
                INSERT INTO document_versions
                    (document_id, version, title, source_status, lifecycle_state, effective_date,
                     classification, source_path, content, content_sha256, metadata_sha256,
                     metadata_provenance, ingestion_status, chunker_version, first_seen_job_id)
                VALUES (:d, :v, :t, :s, :l, :e, :c, :p, :content, :csha, :msha,
                        'normalized_corpus', 'indexed', 1, :j)
                RETURNING version_id
                """
            ),
            {
                "d": record.document_id,
                "v": record.version,
                "t": record.title,
                "s": record.status,
                "l": _lifecycle(record.status),
                "e": record.effective_date,
                "c": record.classification,
                "p": record.source_path,
                "content": record.content,
                "csha": sha256_text(record.content),
                "msha": sha256_json({k: metadata[k] for k in LEGACY_METADATA_FIELDS}),
                "j": job_id,
            },
        ).scalar_one()
        for group in metadata["allowed_groups"]:
            conn.execute(
                text(
                    "INSERT INTO document_version_groups (version_id, group_name, provenance) "
                    "VALUES (:v, :g, 'normalized_corpus')"
                ),
                {"v": version_id, "g": group},
            )
        for chunk in chunk_content(record.content):
            conn.execute(
                text(
                    """
                    INSERT INTO document_chunks
                        (chunk_key, version_id, ordinal, chunk_type, section_label,
                         char_start, char_end, content, content_sha256)
                    VALUES (:k, :v, :o, :t, :l, :s, :e, :c, :h)
                    """
                ),
                {
                    "k": f"{key[0]}@{key[1]}#{chunk.ordinal:04d}",
                    "v": version_id,
                    "o": chunk.ordinal,
                    "t": chunk.chunk_type,
                    "l": chunk.section_label,
                    "s": chunk.char_start,
                    "e": chunk.char_end,
                    "c": chunk.content,
                    "h": sha256_text(chunk.content),
                },
            )
        conn.execute(
            text(
                "INSERT INTO audit_events (job_id, event_type, document_id, version, detail) "
                "VALUES (:j, 'version_created', :d, :v, CAST(:x AS jsonb))"
            ),
            {
                "j": job_id,
                "d": key[0],
                "v": key[1],
                "x": json.dumps({"lifecycle_state": _lifecycle(record.status)}),
            },
        )
    acl_plan = plan_acl(entitlements, set(), set())
    repo.apply_acl(conn, acl_plan)
    # The old schema stores this singleton; current application code no longer does.
    conn.execute(
        text(
            "INSERT INTO acl_policy (policy_id,default_rule,schema_version,source_sha256,provenance) "
            "VALUES (1,'deny',:version,:sha,'supplied_manifest')"
        ),
        {"version": entitlements.schema_version, "sha": entitlements_sha},
    )
    conn.commit()
