"""Storage refactor, step 1 (expand): nullable storage columns and new audit event types.

Adds `source_uri`, `normalized_text_uri` and `original_sha256` to document_versions without
removing anything. Existing rows are filled by the resumable, verified backfill
(`python -m app.storage.backfill`); revision 0003 then removes the legacy columns.

Revision ID: 0002
Revises: 0001
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

OLD_EVENTS = (
    "'version_created','metadata_updated','activation_blocked','content_conflict',"
    "'source_missing','source_restored','acl_updated','rechunked','chunking_failed'"
)
NEW_EVENTS = OLD_EVENTS + ",'storage_backfilled','storage_restored','storage_integrity_failure'"


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE document_versions
            ADD COLUMN source_uri text,
            ADD COLUMN normalized_text_uri text,
            ADD COLUMN original_sha256 char(64)
        """
    )
    op.execute("ALTER TABLE audit_events DROP CONSTRAINT audit_events_event_type_check")
    op.execute(
        f"ALTER TABLE audit_events ADD CONSTRAINT audit_events_event_type_check "
        f"CHECK (event_type IN ({NEW_EVENTS}))"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE audit_events DROP CONSTRAINT audit_events_event_type_check")
    # NOT VALID: audit rows are append-only, so rows with the newer event types must remain;
    # the narrower list is enforced for new rows only.
    op.execute(
        f"ALTER TABLE audit_events ADD CONSTRAINT audit_events_event_type_check "
        f"CHECK (event_type IN ({OLD_EVENTS})) NOT VALID"
    )
    op.execute(
        """
        ALTER TABLE document_versions
            DROP COLUMN source_uri,
            DROP COLUMN normalized_text_uri,
            DROP COLUMN original_sha256
        """
    )
