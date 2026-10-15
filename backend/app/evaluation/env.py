"""Hermetic evaluation environment: a scratch database, a copy of the pack, temporary storage.

Nothing here touches the development database or `storage/`. The scratch database is named
`<POSTGRES_DB>_eval_test` (dropped and recreated; refused unless the name ends in `_test`), is
migrated and ingested from a copy of the assessment pack, embedded with the configured real model,
and dropped again afterwards, so every run starts from the same state.
"""

import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from alembic import command
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import OperationalError

from app.access.identity import IdentityDirectory
from app.config import Settings
from app.datapack import Identity, load_identities
from app.db import alembic_config, make_engine
from app.embeddings.base import EmbedderSpec
from app.evidence.service import EvidenceFinder
from app.ingestion.runner import IngestionReport, run_ingestion
from app.retrieval.service import HybridRetriever
from app.storage import LocalDocumentStorage

EVAL_AS_OF = date(2026, 10, 12)  # fixed "today" so results do not drift with the calendar
SYNTHETIC_NO_GROUPS = "u-eval-nogroups"


class EvaluationSetupError(RuntimeError):
    """The evaluation environment could not be built (not a case failure)."""


@dataclass
class EvalEnv:
    engine: Engine
    settings: Settings
    spec: EmbedderSpec
    pack: Path
    storage: LocalDocumentStorage
    directory: IdentityDirectory
    ingestion: IngestionReport

    def finder(self, *, spec: EmbedderSpec | None = None, **overrides: object) -> EvidenceFinder:
        """A finder bound to the scratch database; `overrides` change retrieval settings."""
        merged = self.settings.model_copy(update=overrides)
        use_spec = self.spec if spec is None else spec
        return EvidenceFinder(HybridRetriever(self.engine, self.directory, merged, use_spec))

    def lexical_only_finder(self, **overrides: object) -> EvidenceFinder:
        merged = self.settings.model_copy(update=overrides)
        return EvidenceFinder(HybridRetriever(self.engine, self.directory, merged, None))

    def reingest(self) -> IngestionReport:
        """Re-ingest the (possibly modified) pack copy and embed what is new."""
        report = run_ingestion(
            self.engine,
            self.pack,
            self.storage,
            embedder_spec=self.spec,
            embedding_batch_size=self.settings.embedding_batch_size,
            embedding_dimension=self.settings.embedding_dimension,
        )
        if report.embedding_error or (report.embedding and report.embedding.failed):
            raise EvaluationSetupError("embedding did not complete in the evaluation environment")
        return report


def _drop_readonly(func: Callable[[str], None], path: str, _exc: object) -> None:
    os.chmod(path, stat.S_IWRITE)  # managed objects are read-only
    func(path)


def _admin(settings: Settings) -> Engine:
    return create_engine(
        settings.sqlalchemy_url(database="postgres"),
        isolation_level="AUTOCOMMIT",
        connect_args={"connect_timeout": 5},
    )


@contextmanager
def evaluation_environment(
    settings: Settings, data_dir: Path, spec: EmbedderSpec
) -> Iterator[EvalEnv]:
    dev_name = settings.sqlalchemy_url().database
    if not dev_name:
        raise EvaluationSetupError("no database name configured")
    name = f"{dev_name}_eval_test"
    if not name.endswith("_test") or name == dev_name:
        raise EvaluationSetupError("refusing to use a database that is not a scratch database")
    admin = _admin(settings)
    workdir = Path(tempfile.mkdtemp(prefix="ekip-eval-"))
    engine: Engine | None = None
    try:
        try:
            with admin.connect() as conn:
                conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
                conn.execute(text(f'CREATE DATABASE "{name}"'))
        except OperationalError as exc:
            raise EvaluationSetupError(
                "PostgreSQL is not reachable; start it with `docker compose up -d db`"
            ) from exc
        url = settings.sqlalchemy_url(database=name)
        storage_root = workdir / "storage"
        command.upgrade(alembic_config(url, storage_dir=storage_root), "head")
        pack = workdir / "data"
        shutil.copytree(data_dir, pack)
        storage = LocalDocumentStorage(storage_root, forbidden_roots=(pack,))
        engine = make_engine(url)
        people = [
            *load_identities(data_dir).users,
            Identity(
                user_id=SYNTHETIC_NO_GROUPS,
                display_name="Evaluation identity without groups",
                department="none",
                roles=[],
                groups=[],
            ),
        ]
        env = EvalEnv(
            engine=engine,
            settings=settings,
            spec=spec,
            pack=pack,
            storage=storage,
            directory=IdentityDirectory(people),
            ingestion=IngestionReport(mode="seed", dry_run=False),
        )
        env.ingestion = env.reingest()
        if env.ingestion.exit_code != 0:
            raise EvaluationSetupError("the supplied pack did not ingest cleanly")
        yield env
    finally:
        if engine is not None:
            engine.dispose()
        try:
            with admin.connect() as conn:
                conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        except OperationalError:
            pass  # nothing to clean if the server is gone
        admin.dispose()
        shutil.rmtree(workdir, onerror=_drop_readonly)
