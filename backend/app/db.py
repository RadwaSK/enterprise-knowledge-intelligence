"""Database engine and Alembic helpers."""

from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import URL

from app.config import get_settings

BACKEND_DIR = Path(__file__).resolve().parents[1]


def make_engine(url: URL | None = None) -> Engine:
    """Small-footprint engine: at most 4 connections, bounded connect and statement time."""
    return create_engine(
        url or get_settings().sqlalchemy_url(),
        pool_size=2,
        max_overflow=2,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5, "options": "-c statement_timeout=30000"},
    )


def alembic_config(url: URL | None = None, storage_dir: Path | None = None) -> Config:
    config = Config(str(BACKEND_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
    if url is not None:
        config.attributes["url"] = url
    if storage_dir is not None:
        config.attributes["storage_dir"] = storage_dir
    return config


def expected_head() -> str:
    head = ScriptDirectory.from_config(alembic_config()).get_current_head()
    if head is None:
        raise RuntimeError("no Alembic migrations found")
    return head
