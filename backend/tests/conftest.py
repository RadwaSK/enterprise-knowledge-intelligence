"""Shared fixtures. Database tests run against isolated `<POSTGRES_DB>_test` databases on the
local Docker server; the development database is never touched, and tests skip (with a reason)
if the server is unreachable. Managed storage always lives in a per-test temporary directory."""

import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError

from app.access.identity import IdentityDirectory
from app.config import Settings, get_settings
from app.db import alembic_config, make_engine
from app.embeddings.base import EmbedderSpec
from app.ingestion.runner import IngestionReport, run_ingestion
from app.retrieval.service import HybridRetriever
from app.storage import LocalDocumentStorage


@pytest.fixture(scope="session")
def data_dir() -> Path:
    path = get_settings().data_dir
    if not (path / "manifest.json").is_file():
        pytest.fail(f"assessment pack not found at {path}")
    return path


@pytest.fixture
def pack_copy(data_dir: Path, tmp_path: Path) -> Path:
    """Disposable copy of the pack so tests never touch the supplied inputs."""
    dest = tmp_path / "data"
    shutil.copytree(data_dir, dest)
    return dest


@pytest.fixture
def storage(tmp_path: Path) -> LocalDocumentStorage:
    return LocalDocumentStorage(tmp_path / "storage")


def _recreate_database(suffix: str) -> URL:
    """Drop and create `<dev database>_<suffix>`; the name must end in `_test`."""
    settings = get_settings()
    dev_name = settings.sqlalchemy_url().database
    assert dev_name, "database name must be configured"
    name = f"{dev_name}_{suffix}"
    assert name.endswith("_test") and name != dev_name
    admin = create_engine(
        settings.sqlalchemy_url(database="postgres"),
        isolation_level="AUTOCOMMIT",
        connect_args={"connect_timeout": 3},
    )
    try:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            conn.execute(text(f'CREATE DATABASE "{name}"'))
    except OperationalError:
        pytest.skip("PostgreSQL is not reachable; run `docker compose up -d db`")
    finally:
        admin.dispose()
    return settings.sqlalchemy_url(database=name)


def _drop_database(url: URL) -> None:
    assert url.database and url.database.endswith("_test")
    admin = create_engine(
        get_settings().sqlalchemy_url(database="postgres"), isolation_level="AUTOCOMMIT"
    )
    try:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{url.database}" WITH (FORCE)'))
    finally:
        admin.dispose()


@pytest.fixture(scope="session")
def test_db_url() -> URL:
    return _recreate_database("test")


@pytest.fixture(scope="session")
def db_engine(test_db_url: URL) -> Iterator[Engine]:
    command.upgrade(alembic_config(test_db_url), "head")
    engine = make_engine(test_db_url)
    yield engine
    engine.dispose()


@pytest.fixture
def db(db_engine: Engine) -> Iterator[Connection]:
    """A connection to the test database with all application tables emptied first."""
    with db_engine.connect() as conn:
        assert conn.execute(text("SELECT current_database()")).scalar_one().endswith("_test")
        tables = (
            conn.execute(
                text(
                    "SELECT quote_ident(tablename) FROM pg_tables "
                    "WHERE schemaname = 'public' AND tablename <> 'alembic_version'"
                )
            )
            .scalars()
            .all()
        )
        conn.execute(text(f"TRUNCATE {', '.join(tables)} RESTART IDENTITY CASCADE"))
        conn.commit()
        yield conn
        conn.rollback()


@pytest.fixture
def migration_db() -> Iterator[Callable[[], URL]]:
    """Factory for a throwaway database used to exercise migrations from older revisions."""
    created: list[URL] = []

    def make() -> URL:
        url = _recreate_database("migration_test")
        created.append(url)
        return url

    yield make
    for url in created:
        _drop_database(url)


# --- Phase 2 helpers ---------------------------------------------------------------------------


@pytest.fixture
def run_ingest(
    db_engine: Engine, storage: LocalDocumentStorage, db: Connection
) -> Callable[..., IngestionReport]:
    # `db` (unused) guarantees each test starts from emptied tables, never from rows left behind
    # by an earlier test.
    def run(pack: Path, **kwargs: Any) -> IngestionReport:
        return run_ingestion(db_engine, pack, storage, **kwargs)

    return run


@pytest.fixture
def directory(data_dir: Path) -> IdentityDirectory:
    """The three supplied identities, loaded from the assessment pack."""
    return IdentityDirectory.from_data_dir(data_dir)


@pytest.fixture
def make_retriever(
    db_engine: Engine, directory: IdentityDirectory
) -> Callable[..., HybridRetriever]:
    def make(
        spec: EmbedderSpec | None = None,
        *,
        identities: IdentityDirectory | None = None,
        require_semantic: bool = False,
        **settings: Any,
    ) -> HybridRetriever:
        return HybridRetriever(
            db_engine,
            identities or directory,
            Settings(**settings),
            spec,
            require_semantic=require_semantic,
        )

    return make
