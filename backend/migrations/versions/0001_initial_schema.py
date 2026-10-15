"""Initial schema: documents, immutable versions, chunks, ACL metadata, ingestion jobs, audit.

Revision ID: 0001
Revises:
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

PROVENANCE = "('supplied_manifest','normalized_corpus','approved_operator','extracted_unverified')"

UPGRADE_SQL = [
    # pgvector. The extension is intentionally NOT dropped on downgrade (see downgrade()).
    "CREATE EXTENSION IF NOT EXISTS vector",
    # --- ingestion jobs -------------------------------------------------------------------
    """
    CREATE TABLE ingestion_jobs (
        job_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        mode text NOT NULL CHECK (mode IN ('seed','incremental')),
        status text NOT NULL CHECK (status IN ('running','completed','failed')),
        started_at timestamptz NOT NULL DEFAULT now(),
        finished_at timestamptz,
        corpus_sha256 char(64) NOT NULL,
        entitlements_sha256 char(64) NOT NULL,
        pack_checksums_verified boolean NOT NULL,
        summary jsonb NOT NULL DEFAULT '{}'::jsonb
    )
    """,
    # --- stable document identity ---------------------------------------------------------
    """
    CREATE TABLE documents (
        document_id text PRIMARY KEY
            CHECK (document_id ~ '^[A-Za-z0-9][A-Za-z0-9._-]*$'),
        first_seen_job_id bigint REFERENCES ingestion_jobs(job_id),
        created_at timestamptz NOT NULL DEFAULT now()
    )
    """,
    # --- immutable versions ---------------------------------------------------------------
    f"""
    CREATE TABLE document_versions (
        version_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        document_id text NOT NULL REFERENCES documents(document_id),
        version text NOT NULL CHECK (version <> ''),
        title text NOT NULL,
        source_status text NOT NULL,
        lifecycle_state text NOT NULL
            CHECK (lifecycle_state IN ('active','retired','suspended','pending','unverified')),
        effective_date date NOT NULL,
        classification text NOT NULL CHECK (classification <> ''),
        source_path text NOT NULL
            CHECK (source_path !~ '^(/|[A-Za-z]:)'
                   AND source_path !~ '(^|[/\\\\])\\.\\.([/\\\\]|$)'),
        content text NOT NULL CHECK (content <> ''),
        content_sha256 char(64) NOT NULL,
        metadata_sha256 char(64) NOT NULL,
        metadata_provenance text NOT NULL CHECK (metadata_provenance IN {PROVENANCE}),
        ingestion_status text NOT NULL DEFAULT 'pending'
            CHECK (ingestion_status IN ('pending','indexed','failed')),
        source_presence text NOT NULL DEFAULT 'present'
            CHECK (source_presence IN ('present','missing')),
        chunker_version integer NOT NULL,
        first_seen_job_id bigint REFERENCES ingestion_jobs(job_id),
        created_at timestamptz NOT NULL DEFAULT now(),
        updated_at timestamptz NOT NULL DEFAULT now(),
        CONSTRAINT uq_document_versions_doc_version UNIQUE (document_id, version)
    )
    """,
    """
    CREATE FUNCTION forbid_version_content_change() RETURNS trigger AS $$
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
    """,
    """
    CREATE FUNCTION forbid_delete() RETURNS trigger AS $$
    BEGIN
        RAISE EXCEPTION '% rows are never deleted by the application', TG_TABLE_NAME
            USING ERRCODE = 'integrity_constraint_violation';
    END $$ LANGUAGE plpgsql
    """,
    """
    CREATE TRIGGER trg_document_versions_immutable BEFORE UPDATE ON document_versions
        FOR EACH ROW EXECUTE FUNCTION forbid_version_content_change()
    """,
    """
    CREATE TRIGGER trg_document_versions_no_delete BEFORE DELETE ON document_versions
        FOR EACH ROW EXECUTE FUNCTION forbid_delete()
    """,
    # --- chunks (derived state; embeddings stay NULL until Phase 2) -------------------------
    """
    CREATE TABLE document_chunks (
        chunk_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        chunk_key text NOT NULL UNIQUE,
        version_id bigint NOT NULL REFERENCES document_versions(version_id),
        ordinal integer NOT NULL CHECK (ordinal >= 0),
        chunk_type text NOT NULL CHECK (chunk_type IN ('prose','structured')),
        section_label text,
        char_start integer NOT NULL CHECK (char_start >= 0),
        char_end integer NOT NULL,
        content text NOT NULL CHECK (content <> ''),
        content_sha256 char(64) NOT NULL,
        tsv tsvector GENERATED ALWAYS AS (
            setweight(to_tsvector('english'::regconfig, coalesce(section_label, '')), 'B')
            || setweight(to_tsvector('english'::regconfig, content), 'A')
        ) STORED,
        embedding vector(384),
        embedding_status text NOT NULL DEFAULT 'pending'
            CHECK (embedding_status IN ('pending','embedded','failed')),
        embedding_model text,
        embedded_content_sha256 char(64),
        CONSTRAINT uq_document_chunks_version_ordinal UNIQUE (version_id, ordinal),
        CONSTRAINT ck_chunk_span CHECK (char_end > char_start),
        CONSTRAINT ck_chunk_embedding_consistent CHECK (
            (embedding_status = 'embedded')
            = (embedding IS NOT NULL AND embedding_model IS NOT NULL
               AND embedded_content_sha256 IS NOT NULL)
        )
    )
    """,
    "CREATE INDEX ix_document_chunks_tsv ON document_chunks USING gin (tsv)",
    # No ANN (HNSW/IVFFlat) index: exact cosine scan over a few dozen rows is faster and avoids
    # approximate-recall effects. Revisit when the corpus grows (see README).
    # --- ACL metadata (separate from lifecycle; enforcement is Phase 2) ----------------------
    f"""
    CREATE TABLE acl_policy (
        policy_id smallint PRIMARY KEY CHECK (policy_id = 1),
        default_rule text NOT NULL CHECK (default_rule = 'deny'),
        schema_version text NOT NULL,
        source_sha256 char(64) NOT NULL,
        provenance text NOT NULL CHECK (provenance IN {PROVENANCE}),
        updated_at timestamptz NOT NULL DEFAULT now()
    )
    """,
    f"""
    CREATE TABLE acl_classification_rules (
        rule_id text NOT NULL,
        classification text NOT NULL,
        group_name text NOT NULL,
        provenance text NOT NULL CHECK (provenance IN {PROVENANCE}),
        PRIMARY KEY (rule_id, group_name)
    )
    """,
    f"""
    CREATE TABLE acl_document_overrides (
        document_id text NOT NULL REFERENCES documents(document_id),
        group_name text NOT NULL,
        effect text NOT NULL CHECK (effect IN ('allow','deny')),
        provenance text NOT NULL CHECK (provenance IN {PROVENANCE}),
        PRIMARY KEY (document_id, group_name)
    )
    """,
    f"""
    CREATE TABLE document_version_groups (
        version_id bigint NOT NULL REFERENCES document_versions(version_id),
        group_name text NOT NULL,
        provenance text NOT NULL CHECK (provenance IN {PROVENANCE}),
        PRIMARY KEY (version_id, group_name)
    )
    """,
    # --- optional relationships (empty unless explicit in source data) -----------------------
    f"""
    CREATE TABLE document_relationships (
        relationship_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        from_version_id bigint NOT NULL REFERENCES document_versions(version_id),
        to_version_id bigint NOT NULL REFERENCES document_versions(version_id),
        relation_type text NOT NULL CHECK (relation_type IN ('supersedes','amends','clarifies')),
        verification text NOT NULL DEFAULT 'unverified'
            CHECK (verification IN ('source_supplied','unverified','operator_approved')),
        provenance text NOT NULL CHECK (provenance IN {PROVENANCE}),
        created_at timestamptz NOT NULL DEFAULT now(),
        CONSTRAINT uq_document_relationships UNIQUE (from_version_id, to_version_id, relation_type),
        CONSTRAINT ck_relationship_distinct CHECK (from_version_id <> to_version_id)
    )
    """,
    # --- append-only audit trail for ingestion decisions (no document text) ------------------
    """
    CREATE TABLE audit_events (
        event_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        occurred_at timestamptz NOT NULL DEFAULT now(),
        job_id bigint REFERENCES ingestion_jobs(job_id),
        event_type text NOT NULL CHECK (event_type IN (
            'version_created','metadata_updated','activation_blocked','content_conflict',
            'source_missing','source_restored','acl_updated','rechunked','chunking_failed')),
        document_id text,
        version text,
        detail jsonb NOT NULL DEFAULT '{}'::jsonb
    )
    """,
    """
    CREATE FUNCTION forbid_audit_change() RETURNS trigger AS $$
    BEGIN
        RAISE EXCEPTION 'audit_events is append-only'
            USING ERRCODE = 'integrity_constraint_violation';
    END $$ LANGUAGE plpgsql
    """,
    """
    CREATE TRIGGER trg_audit_events_append_only BEFORE UPDATE OR DELETE ON audit_events
        FOR EACH ROW EXECUTE FUNCTION forbid_audit_change()
    """,
]

DOWNGRADE_SQL = [
    "DROP TABLE IF EXISTS audit_events",
    "DROP FUNCTION IF EXISTS forbid_audit_change()",
    "DROP TABLE IF EXISTS document_relationships",
    "DROP TABLE IF EXISTS document_version_groups",
    "DROP TABLE IF EXISTS acl_document_overrides",
    "DROP TABLE IF EXISTS acl_classification_rules",
    "DROP TABLE IF EXISTS acl_policy",
    "DROP TABLE IF EXISTS document_chunks",
    "DROP TABLE IF EXISTS document_versions",
    "DROP FUNCTION IF EXISTS forbid_delete()",
    "DROP FUNCTION IF EXISTS forbid_version_content_change()",
    "DROP TABLE IF EXISTS documents",
    "DROP TABLE IF EXISTS ingestion_jobs",
    # The `vector` extension is left installed: dropping it could affect other objects that use it.
]


def upgrade() -> None:
    for statement in UPGRADE_SQL:
        op.execute(statement)


def downgrade() -> None:
    for statement in DOWNGRADE_SQL:
        op.execute(statement)
