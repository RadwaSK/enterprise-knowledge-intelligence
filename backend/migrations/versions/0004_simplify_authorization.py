"""Default deny is code; remove the unused relationship table.

No document, chunk, embedding, ACL grant/deny, ingestion job or audit row is changed.
Relationship rows block this migration rather than being silently discarded. Export and
review any such data before attempting removal; there is no destructive override switch.
Legacy policy provenance remains available in a pre-migration database backup and the
entitlements hashes already recorded on ingestion_jobs. Old revisions remain unchanged.
"""

import importlib

from alembic import op
from sqlalchemy import text

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    # Keep concurrent legacy ingestion out until the transactional migration commits.
    op.execute("LOCK TABLE acl_policy, document_relationships IN ACCESS EXCLUSIVE MODE")
    if conn.execute(text("SELECT count(*) FROM document_relationships")).scalar_one():
        raise RuntimeError("relationship rows exist; refusing to discard data")
    if conn.execute(text("SELECT 1 FROM acl_policy WHERE default_rule <> 'deny'")).first():
        raise RuntimeError("unsupported legacy policy; migration refused")
    op.drop_table("document_relationships")
    op.drop_table("acl_policy")


def downgrade() -> None:
    # Restore the exact old table definitions, with no invented relationships or provenance.
    # Empty acl_policy makes the OLD application fail closed until seed ingestion runs.
    initial = importlib.import_module("migrations.versions.0001_initial_schema")
    for sql in initial.UPGRADE_SQL:
        if "CREATE TABLE acl_policy (" in sql or "CREATE TABLE document_relationships (" in sql:
            op.execute(sql)
