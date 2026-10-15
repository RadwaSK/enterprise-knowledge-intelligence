"""Storage refactor, step 2 (contract): remove content, source_path and unused columns.

Safety gate: before anything is dropped, every stored version must have its original and
normalized objects in managed storage, with SHA-256 hashes matching PostgreSQL, the legacy
`content` column byte-identical to the stored normalized text, and chunk offsets valid against
that text. If any check fails the migration raises and changes nothing; run
`python -m app.storage.backfill`, then `alembic upgrade head` again.

Removed from document_versions: content, source_path, metadata_provenance, chunker_version.
Made mandatory: source_uri, normalized_text_uri, original_sha256 (with canonical-URI checks).

Revision ID: 0003
Revises: 0002
"""

from pathlib import Path

from alembic import context, op
from sqlalchemy import text

from app.config import get_settings
from app.storage import LocalDocumentStorage, get_storage
from app.storage.integrity import describe, verify_storage

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

URI_PREFIX = "'local://documents/' || document_id || '/v' || version"

NEW_FUNCTION = """
CREATE OR REPLACE FUNCTION forbid_version_content_change() RETURNS trigger AS $$
BEGIN
    IF NEW.document_id IS DISTINCT FROM OLD.document_id
       OR NEW.version IS DISTINCT FROM OLD.version
       OR NEW.content_sha256 IS DISTINCT FROM OLD.content_sha256
       OR NEW.original_sha256 IS DISTINCT FROM OLD.original_sha256
       OR NEW.source_uri IS DISTINCT FROM OLD.source_uri
       OR NEW.normalized_text_uri IS DISTINCT FROM OLD.normalized_text_uri THEN
        RAISE EXCEPTION 'document version identity, content hashes and storage URIs are immutable'
            USING ERRCODE = 'integrity_constraint_violation';
    END IF;
    RETURN NEW;
END $$ LANGUAGE plpgsql
"""

OLD_FUNCTION = """
CREATE OR REPLACE FUNCTION forbid_version_content_change() RETURNS trigger AS $$
BEGIN
    IF NEW.document_id IS DISTINCT FROM OLD.document_id
       OR NEW.version IS DISTINCT FROM OLD.version
       OR NEW.content IS DISTINCT FROM OLD.content
       OR NEW.content_sha256 IS DISTINCT FROM OLD.content_sha256 THEN
        RAISE EXCEPTION 'document version identity and content are immutable'
            USING ERRCODE = 'integrity_constraint_violation';
    END IF;
    RETURN NEW;
END $$ LANGUAGE plpgsql
"""


def _storage() -> LocalDocumentStorage:
    override = context.config.attributes.get("storage_dir")
    return get_storage(get_settings(), root=Path(override) if override else None)


def _gate(include_db_content: bool, action: str) -> None:
    checked, problems = verify_storage(
        op.get_bind(), _storage(), include_db_content=include_db_content
    )
    if problems:
        listed = "; ".join(str(p) for p in problems[:10])
        raise RuntimeError(
            f"refusing to {action}: {len(problems)} storage integrity problem(s) in {checked} "
            f"version(s) {describe(problems)} [{listed}]. Run `python -m app.storage.backfill` "
            "(and fix reported problems), then `alembic upgrade head` again."
        )


def upgrade() -> None:
    _gate(include_db_content=True, action="drop legacy content columns")
    op.execute(NEW_FUNCTION)
    op.execute(
        """
        ALTER TABLE document_versions
            ALTER COLUMN source_uri SET NOT NULL,
            ALTER COLUMN normalized_text_uri SET NOT NULL,
            ALTER COLUMN original_sha256 SET NOT NULL
        """
    )
    op.execute(
        rf"""
        ALTER TABLE document_versions
            ADD CONSTRAINT ck_versions_source_uri CHECK (
                source_uri ~ '^local://documents/[A-Za-z0-9][A-Za-z0-9._-]*/v[A-Za-z0-9][A-Za-z0-9._-]*/original\.[a-z0-9]{{1,8}}$'
                AND starts_with(source_uri, {URI_PREFIX} || '/original.')),
            ADD CONSTRAINT ck_versions_normalized_uri CHECK (
                normalized_text_uri = {URI_PREFIX} || '/normalized.txt'),
            ADD CONSTRAINT ck_versions_original_sha256 CHECK (original_sha256 ~ '^[0-9a-f]{{64}}$'),
            ADD CONSTRAINT uq_versions_source_uri UNIQUE (source_uri),
            ADD CONSTRAINT uq_versions_normalized_text_uri UNIQUE (normalized_text_uri)
        """
    )
    op.execute(
        """
        ALTER TABLE document_versions
            DROP COLUMN content,
            DROP COLUMN source_path,
            DROP COLUMN metadata_provenance,
            DROP COLUMN chunker_version
        """
    )


def downgrade() -> None:
    """Restore the legacy columns from managed storage (content) and audit history (origin path).

    `source_path` is restored from the `origin_path` recorded in the audit trail when present,
    otherwise it falls back to the managed object's relative path. `metadata_provenance` becomes
    'normalized_corpus' and `chunker_version` 1 for all rows.
    """
    _gate(include_db_content=False, action="restore legacy content columns")
    op.execute(
        """
        ALTER TABLE document_versions
            ADD COLUMN content text,
            ADD COLUMN source_path text,
            ADD COLUMN metadata_provenance text NOT NULL DEFAULT 'normalized_corpus',
            ADD COLUMN chunker_version integer NOT NULL DEFAULT 1
        """
    )
    conn, storage = op.get_bind(), _storage()
    rows = conn.execute(
        text(
            "SELECT version_id, document_id, version, source_uri, normalized_text_uri "
            "FROM document_versions"
        )
    ).all()
    for version_id, document_id, version, source_uri, normalized_uri in rows:
        origin = conn.execute(
            text(
                "SELECT detail->>'origin_path' FROM audit_events "
                "WHERE document_id = :d AND version = :v AND detail->>'origin_path' IS NOT NULL "
                "ORDER BY event_id DESC LIMIT 1"
            ),
            {"d": document_id, "v": version},
        ).scalar()
        conn.execute(
            text(
                "UPDATE document_versions SET content = :c, source_path = :p WHERE version_id = :i"
            ),
            {
                "c": storage.get(normalized_uri).decode("utf-8"),
                "p": origin or source_uri.removeprefix("local://"),
                "i": version_id,
            },
        )
    op.execute(OLD_FUNCTION)
    op.execute(
        r"""
        ALTER TABLE document_versions
            ALTER COLUMN content SET NOT NULL,
            ALTER COLUMN source_path SET NOT NULL,
            ALTER COLUMN metadata_provenance DROP DEFAULT,
            ALTER COLUMN chunker_version DROP DEFAULT,
            ADD CONSTRAINT document_versions_content_check CHECK (content <> ''),
            ADD CONSTRAINT document_versions_source_path_check CHECK (
                source_path !~ '^(/|[A-Za-z]:)' AND source_path !~ '(^|[/\\])\.\.([/\\]|$)'),
            ADD CONSTRAINT document_versions_metadata_provenance_check CHECK (
                metadata_provenance IN ('supplied_manifest','normalized_corpus',
                                        'approved_operator','extracted_unverified'))
        """
    )
    op.execute(
        """
        ALTER TABLE document_versions
            DROP CONSTRAINT ck_versions_source_uri,
            DROP CONSTRAINT ck_versions_normalized_uri,
            DROP CONSTRAINT ck_versions_original_sha256,
            DROP CONSTRAINT uq_versions_source_uri,
            DROP CONSTRAINT uq_versions_normalized_text_uri,
            ALTER COLUMN source_uri DROP NOT NULL,
            ALTER COLUMN normalized_text_uri DROP NOT NULL,
            ALTER COLUMN original_sha256 DROP NOT NULL
        """
    )
