"""SQL reads and writes for ingestion. Every function takes an open SQLAlchemy connection and
never commits; the caller owns the transaction."""

import json
from collections.abc import Iterable
from typing import Any

from sqlalchemy import Connection, text

from app.chunking import Chunk
from app.hashing import sha256_text
from app.ingestion.models import (
    METADATA_FIELDS,
    SECURITY_FIELDS,
    AclPlan,
    ExistingVersion,
    Key,
    SourceVersion,
    metadata_hash,
)

# Provenance of the three inputs (values from the CHECK-constrained vocabulary).
CORPUS_PROVENANCE = "normalized_corpus"
ENTITLEMENTS_PROVENANCE = "supplied_manifest"

ADVISORY_LOCK_ID = 727_001  # serializes ingestion runs


def chunk_key(document_id: str, version: str, ordinal: int) -> str:
    return f"{document_id}@{version}#{ordinal:04d}"


# --- reads ----------------------------------------------------------------------------------


def count_versions(conn: Connection) -> int:
    return int(conn.execute(text("SELECT count(*) FROM document_versions")).scalar_one())


def load_existing(conn: Connection) -> dict[Key, ExistingVersion]:
    rows = conn.execute(
        text(
            """
            SELECT v.version_id, v.document_id, v.version, v.content_sha256, v.original_sha256,
                   v.title, v.source_status, v.lifecycle_state,
                   v.effective_date::text AS effective_date, v.classification,
                   v.source_presence, v.ingestion_status, v.source_uri, v.normalized_text_uri,
                   COALESCE(array_agg(g.group_name ORDER BY g.group_name)
                            FILTER (WHERE g.group_name IS NOT NULL), '{}') AS groups
            FROM document_versions v
            LEFT JOIN document_version_groups g USING (version_id)
            GROUP BY v.version_id
            """
        )
    ).mappings()
    existing: dict[Key, ExistingVersion] = {}
    for r in rows:
        metadata = {name: r[name] for name in METADATA_FIELDS if name != "allowed_groups"}
        metadata["allowed_groups"] = list(r["groups"])
        key = (r["document_id"], r["version"])
        existing[key] = ExistingVersion(
            r["version_id"],
            key,
            r["content_sha256"].strip(),
            r["original_sha256"].strip(),
            metadata,
            r["lifecycle_state"],
            r["source_presence"],
            r["ingestion_status"],
            r["source_uri"],
            r["normalized_text_uri"],
        )
    return existing


def load_acl(
    conn: Connection,
) -> tuple[set[tuple[str, str, str]], set[tuple[str, str, str]]]:
    rules = {
        (r[0], r[1], r[2])
        for r in conn.execute(
            text("SELECT rule_id, classification, group_name FROM acl_classification_rules")
        )
    }
    overrides = {
        (r[0], r[1], r[2])
        for r in conn.execute(
            text("SELECT document_id, group_name, effect FROM acl_document_overrides")
        )
    }
    return rules, overrides


# --- jobs and audit -------------------------------------------------------------------------


def create_job(
    conn: Connection, mode: str, corpus_sha: str, entitlements_sha: str, checksums_ok: bool
) -> int:
    return int(
        conn.execute(
            text(
                """
                INSERT INTO ingestion_jobs
                    (mode, status, corpus_sha256, entitlements_sha256, pack_checksums_verified)
                VALUES (:mode, 'running', :c, :e, :ok) RETURNING job_id
                """
            ),
            {"mode": mode, "c": corpus_sha, "e": entitlements_sha, "ok": checksums_ok},
        ).scalar_one()
    )


def finish_job(conn: Connection, job_id: int, status: str, summary: dict[str, Any]) -> None:
    conn.execute(
        text(
            "UPDATE ingestion_jobs SET status = :s, finished_at = now(), "
            "summary = CAST(:summary AS jsonb) WHERE job_id = :id"
        ),
        {"s": status, "summary": json.dumps(summary), "id": job_id},
    )


def audit(
    conn: Connection,
    job_id: int | None,
    event_type: str,
    key: Key | None,
    detail: dict[str, Any],
) -> None:
    conn.execute(
        text(
            """
            INSERT INTO audit_events (job_id, event_type, document_id, version, detail)
            VALUES (:job, :type, :doc, :ver, CAST(:detail AS jsonb))
            """
        ),
        {
            "job": job_id,
            "type": event_type,
            "doc": key[0] if key else None,
            "ver": key[1] if key else None,
            "detail": json.dumps(detail, sort_keys=True),
        },
    )


def audit_once(
    conn: Connection, job_id: int, event_type: str, key: Key, detail: dict[str, Any]
) -> bool:
    """Write an audit event unless an identical one already exists (keeps reruns idempotent)."""
    exists = conn.execute(
        text(
            """
            SELECT 1 FROM audit_events
            WHERE event_type = :type AND document_id = :doc AND version = :ver
              AND detail = CAST(:detail AS jsonb) LIMIT 1
            """
        ),
        {"type": event_type, "doc": key[0], "ver": key[1], "detail": json.dumps(detail)},
    ).first()
    if exists:
        return False
    audit(conn, job_id, event_type, key, detail)
    return True


# --- version and chunk writes ---------------------------------------------------------------


def insert_version(
    conn: Connection,
    job_id: int,
    src: SourceVersion,
    lifecycle_state: str,
    ingestion_status: str,
    source_uri: str,
    normalized_text_uri: str,
) -> int:
    conn.execute(
        text(
            "INSERT INTO documents (document_id, first_seen_job_id) VALUES (:d, :j) "
            "ON CONFLICT (document_id) DO NOTHING"
        ),
        {"d": src.document_id, "j": job_id},
    )
    md = src.metadata
    version_id = conn.execute(
        text(
            """
            INSERT INTO document_versions
                (document_id, version, title, source_status, lifecycle_state, effective_date,
                 classification, source_uri, normalized_text_uri, original_sha256,
                 content_sha256, metadata_sha256, ingestion_status, first_seen_job_id)
            VALUES (:doc, :ver, :title, :status, :life, :eff, :cls, :suri, :nuri, :osha,
                    :csha, :msha, :ing, :job)
            RETURNING version_id
            """
        ),
        {
            "doc": src.document_id,
            "ver": src.version,
            "title": md["title"],
            "status": md["source_status"],
            "life": lifecycle_state,
            "eff": md["effective_date"],
            "cls": md["classification"],
            "suri": source_uri,
            "nuri": normalized_text_uri,
            "osha": src.original_sha256,
            "csha": src.content_sha256,
            "msha": metadata_hash(md),
            "ing": ingestion_status,
            "job": job_id,
        },
    ).scalar_one()
    set_version_groups(conn, int(version_id), md["allowed_groups"])
    return int(version_id)


def set_version_groups(conn: Connection, version_id: int, groups: Iterable[str]) -> None:
    wanted = set(groups)
    conn.execute(
        text(
            "DELETE FROM document_version_groups WHERE version_id = :v "
            "AND NOT (group_name = ANY(CAST(:keep AS text[])))"
        ),
        {"v": version_id, "keep": sorted(wanted)},
    )
    for group in sorted(wanted):
        conn.execute(
            text(
                "INSERT INTO document_version_groups (version_id, group_name, provenance) "
                "VALUES (:v, :g, :p) ON CONFLICT DO NOTHING"
            ),
            {"v": version_id, "g": group, "p": CORPUS_PROVENANCE},
        )


def replace_chunks(
    conn: Connection, version_id: int, key: Key, chunks: list[Chunk], *, status: str
) -> None:
    """(Re)create the derived chunk rows of one version, then set its ingestion status."""
    conn.execute(text("DELETE FROM document_chunks WHERE version_id = :v"), {"v": version_id})
    if chunks:
        conn.execute(
            text(
                """
                INSERT INTO document_chunks
                    (chunk_key, version_id, ordinal, chunk_type, section_label,
                     char_start, char_end, content, content_sha256)
                VALUES (:ck, :v, :o, :t, :label, :s, :e, :content, :sha)
                """
            ),
            [
                {
                    "ck": chunk_key(key[0], key[1], c.ordinal),
                    "v": version_id,
                    "o": c.ordinal,
                    "t": c.chunk_type,
                    "label": c.section_label,
                    "s": c.char_start,
                    "e": c.char_end,
                    "content": c.content,
                    "sha": sha256_text(c.content),
                }
                for c in chunks
            ],
        )
    conn.execute(
        text(
            "UPDATE document_versions SET ingestion_status = :s, updated_at = now() "
            "WHERE version_id = :v"
        ),
        {"s": status, "v": version_id},
    )


def update_metadata(
    conn: Connection, version_id: int, metadata: dict[str, Any], lifecycle_state: str
) -> None:
    conn.execute(
        text(
            """
            UPDATE document_versions
            SET title = :title, source_status = :status, lifecycle_state = :life,
                effective_date = :eff, classification = :cls,
                metadata_sha256 = :msha, updated_at = now()
            WHERE version_id = :v
            """
        ),
        {
            "title": metadata["title"],
            "status": metadata["source_status"],
            "life": lifecycle_state,
            "eff": metadata["effective_date"],
            "cls": metadata["classification"],
            "msha": metadata_hash(metadata),
            "v": version_id,
        },
    )
    set_version_groups(conn, version_id, metadata["allowed_groups"])


def set_source_presence(conn: Connection, version_id: int, presence: str) -> None:
    conn.execute(
        text(
            "UPDATE document_versions SET source_presence = :p, updated_at = now() "
            "WHERE version_id = :v"
        ),
        {"p": presence, "v": version_id},
    )


# --- ACL writes -----------------------------------------------------------------------------


def apply_acl(conn: Connection, plan: AclPlan) -> None:
    for rule_id, _classification, group in plan.rules_remove:
        conn.execute(
            text("DELETE FROM acl_classification_rules WHERE rule_id = :r AND group_name = :g"),
            {"r": rule_id, "g": group},
        )
    for rule_id, classification, group in sorted(plan.rules_add):
        conn.execute(
            text(
                "INSERT INTO acl_classification_rules (rule_id, classification, group_name, "
                "provenance) VALUES (:r, :c, :g, :p)"
            ),
            {"r": rule_id, "c": classification, "g": group, "p": ENTITLEMENTS_PROVENANCE},
        )
    for doc_id, group, _effect in plan.overrides_remove:
        conn.execute(
            text("DELETE FROM acl_document_overrides WHERE document_id = :d AND group_name = :g"),
            {"d": doc_id, "g": group},
        )
    for doc_id, group, effect in sorted(plan.overrides_add):
        conn.execute(
            text(
                "INSERT INTO acl_document_overrides (document_id, group_name, effect, provenance) "
                "VALUES (:d, :g, :e, :p) ON CONFLICT (document_id, group_name) "
                "DO UPDATE SET effect = EXCLUDED.effect, provenance = EXCLUDED.provenance"
            ),
            {"d": doc_id, "g": group, "e": effect, "p": ENTITLEMENTS_PROVENANCE},
        )


def pending_embedding_chunks(conn: Connection, limit: int = 100) -> list[tuple[int, str]]:
    """(chunk_id, chunk_key) of chunks still awaiting an embedding (pending or failed).

    Embedding generation is a separate, retryable step (Phase 2): it can poll this list, embed,
    and mark chunks 'embedded' or 'failed' without touching ingestion state.
    """
    rows = conn.execute(
        text(
            "SELECT chunk_id, chunk_key FROM document_chunks "
            "WHERE embedding_status IN ('pending', 'failed') ORDER BY chunk_id LIMIT :n"
        ),
        {"n": limit},
    )
    return [(r[0], r[1]) for r in rows]


def security_change_detail(applied: dict[str, tuple[Any, Any]]) -> dict[str, Any]:
    """Audit detail for a metadata update: values for security fields, names only for the rest."""
    detail: dict[str, Any] = {"fields": sorted(applied)}
    for name in SECURITY_FIELDS:
        if name in applied:
            detail[name] = {"from": applied[name][0], "to": applied[name][1]}
    return detail
