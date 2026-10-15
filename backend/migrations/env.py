"""Alembic environment. The database URL comes from application settings (POSTGRES_* or
DATABASE_URL), or from `config.attributes["url"]` when set programmatically (used by tests)."""

from alembic import context
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

from app.config import get_settings

config = context.config


def _url() -> URL:
    override = config.attributes.get("url")
    return override if override is not None else get_settings().sqlalchemy_url()


def run_migrations_online() -> None:
    engine = create_engine(_url(), pool_size=1, max_overflow=0)
    try:
        with engine.connect() as connection:
            # One transaction per revision: if a later revision's safety gate fails, earlier
            # revisions stay applied so the documented recovery step (backfill) can run.
            context.configure(
                connection=connection, target_metadata=None, transaction_per_migration=True
            )
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    raise RuntimeError("offline migrations are not supported; run against a database")
run_migrations_online()
