"""Backfill managed storage for versions ingested before the storage refactor.

Run between migrations 0002 (adds nullable storage columns) and 0003 (drops `content` etc.):

    alembic upgrade 0002
    python -m app.storage.backfill [--dry-run]
    alembic upgrade head

Safety model:
* The supplied pack is verified first (checksums included). The original file for each version
  is located only through the version's stored `source_path`, which must agree with
  `manifest.json`; nothing is guessed. Any ambiguity or missing/mismatching input aborts the run
  *before any write* and lists every problem.
* Objects are written write-once and idempotently (identical bytes are accepted, different bytes
  are refused), then read back and hash-verified; only then are the URIs saved, one version per
  transaction. A crash or rerun resumes where it stopped; filesystem writes are never assumed to
  roll back with the database.
* Nothing is deleted. The legacy `content` column is only dropped by revision 0003, whose gate
  re-verifies every object, hash, the DB text and the chunk offsets.
"""

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import OperationalError

from app.config import get_settings
from app.datapack import load_manifest, safe_join, validate_pack
from app.db import make_engine
from app.hashing import sha256_bytes, sha256_text
from app.ingestion import repository as repo
from app.ingestion.models import metadata_hash
from app.storage import (
    DocumentStorage,
    StorageConfigError,
    StorageError,
    document_uris,
    get_storage,
)
from app.storage.integrity import IntegrityProblem, describe, verify_storage

LEGACY_REVISION = "0002"


class BackfillBlocked(RuntimeError):
    """Pre-flight found problems; nothing was written."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__(f"backfill blocked ({len(problems)} problems)")
        self.problems = problems


class BackfillNotApplicable(RuntimeError):
    """The database is not in the state this backfill works on."""


@dataclass
class BackfillReport:
    dry_run: bool
    versions_total: int = 0
    to_backfill: int = 0
    backfilled: int = 0
    objects_written: int = 0
    verified_versions: int = 0
    problems: list[IntegrityProblem] = field(default_factory=list)
    note: str = ""

    @property
    def exit_code(self) -> int:
        return 2 if self.problems else 0


@dataclass
class _Todo:
    version_id: int
    key: tuple[str, str]
    content: str
    origin_path: str
    original_file: Path
    original_bytes: bytes
    source_uri: str
    normalized_uri: str


def _current_revision(conn: Connection) -> str | None:
    if conn.execute(text("SELECT to_regclass('alembic_version')")).scalar_one() is None:
        return None
    return conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one_or_none()


def _preflight(
    conn: Connection, storage: DocumentStorage, data_dir: Path
) -> tuple[list[_Todo], int]:
    manifest_paths = {(d.document_id, d.version): d.path for d in load_manifest(data_dir).documents}
    rows = (
        conn.execute(
            text(
                """
            SELECT version_id, document_id, version, content, content_sha256, source_path,
                   source_uri, normalized_text_uri, original_sha256
            FROM document_versions ORDER BY document_id, version
            """
            )
        )
        .mappings()
        .all()
    )
    problems: list[str] = []
    todo: list[_Todo] = []
    for r in rows:
        key = (r["document_id"], r["version"])
        label = f"{key[0]} v{key[1]}"
        if r["source_uri"] and r["normalized_text_uri"] and r["original_sha256"]:
            continue  # already backfilled; verified at the end
        if sha256_text(r["content"]) != r["content_sha256"].strip():
            problems.append(f"{label}: stored text does not match its content_sha256")
            continue
        if manifest_paths.get(key) != r["source_path"]:
            problems.append(f"{label}: stored source_path is not confirmed by manifest.json")
            continue
        original = safe_join(data_dir, r["source_path"])
        if original is None or not original.is_file():
            problems.append(f"{label}: original source file is missing from the pack")
            continue
        try:
            source_uri, normalized_uri = document_uris(key[0], key[1], original.suffix)
        except StorageError:
            problems.append(f"{label}: cannot build a safe storage URI")
            continue
        original_bytes = original.read_bytes()
        for uri, expected in (
            (source_uri, sha256_bytes(original_bytes)),
            (normalized_uri, r["content_sha256"].strip()),
        ):
            if storage.exists(uri) and storage.sha256(uri) != expected:
                problems.append(f"{label}: a different object already exists in storage")
        todo.append(
            _Todo(
                r["version_id"],
                key,
                r["content"],
                r["source_path"],
                original,
                original_bytes,
                source_uri,
                normalized_uri,
            )
        )
    if problems:
        raise BackfillBlocked(problems)
    return todo, len(rows)


def _metadata_for(conn: Connection, version_id: int) -> dict[str, Any]:
    row = (
        conn.execute(
            text(
                "SELECT title, source_status, effective_date::text AS effective_date, "
                "classification FROM document_versions WHERE version_id = :v"
            ),
            {"v": version_id},
        )
        .mappings()
        .one()
    )
    groups = (
        conn.execute(
            text("SELECT group_name FROM document_version_groups WHERE version_id = :v ORDER BY 1"),
            {"v": version_id},
        )
        .scalars()
        .all()
    )
    return {**row, "allowed_groups": list(groups)}


def _backfill_one(conn: Connection, storage: DocumentStorage, item: _Todo) -> int:
    created = int(storage.put(item.source_uri, item.original_bytes).created)
    created += int(storage.put(item.normalized_uri, item.content.encode("utf-8")).created)
    original_sha = sha256_bytes(item.original_bytes)
    storage.verify(item.source_uri, original_sha)
    storage.verify(item.normalized_uri, sha256_text(item.content))
    conn.execute(
        text(
            """
            UPDATE document_versions
            SET source_uri = :s, normalized_text_uri = :n, original_sha256 = :o,
                metadata_sha256 = :m, updated_at = now()
            WHERE version_id = :v
            """
        ),
        {
            "s": item.source_uri,
            "n": item.normalized_uri,
            "o": original_sha,
            "m": metadata_hash(_metadata_for(conn, item.version_id)),
            "v": item.version_id,
        },
    )
    repo.audit(
        conn,
        None,
        "storage_backfilled",
        item.key,
        {
            "origin_path": item.origin_path,
            "original_sha256": original_sha,
            "content_sha256": sha256_text(item.content),
        },
    )
    return created


def run_backfill(
    engine: Engine, storage: DocumentStorage, data_dir: Path, *, dry_run: bool = False
) -> BackfillReport:
    pack_problems = validate_pack(data_dir).problems
    if pack_problems:
        raise BackfillBlocked(pack_problems)
    report = BackfillReport(dry_run=dry_run)
    try:
        with engine.connect() as conn:
            revision = _current_revision(conn)
            if revision is None:
                raise BackfillNotApplicable("no schema found; run `alembic upgrade 0002` first")
            if revision == "0001":
                raise BackfillNotApplicable("run `alembic upgrade 0002` before the backfill")
            legacy = revision == LEGACY_REVISION
            if not legacy:
                report.note = "schema is past the legacy columns; nothing to backfill, verifying"
            else:
                todo, report.versions_total = _preflight(conn, storage, data_dir)
                conn.rollback()
                report.to_backfill = len(todo)
                if not dry_run:
                    for item in todo:
                        report.objects_written += _backfill_one(conn, storage, item)
                        conn.commit()
                        report.backfilled += 1
            if not dry_run or not legacy:
                report.verified_versions, report.problems = verify_storage(
                    conn, storage, include_db_content=legacy
                )
            conn.rollback()
    except OperationalError as exc:
        raise BackfillNotApplicable("database operation failed or database unreachable") from exc
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.storage.backfill", description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="pre-flight only; write nothing")
    args = parser.parse_args(argv)
    settings = get_settings()
    engine = make_engine(settings.sqlalchemy_url())
    try:
        report = run_backfill(
            engine, get_storage(settings), settings.data_dir, dry_run=args.dry_run
        )
    except BackfillBlocked as exc:
        print(f"BLOCKED (nothing written): {exc}", file=sys.stderr)
        for line in exc.problems:
            print(f"  - {line}", file=sys.stderr)
        return 1
    except (BackfillNotApplicable, StorageConfigError) as exc:
        print(f"NOT APPLICABLE: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()
    label = "DRY RUN (nothing written)" if report.dry_run else "done"
    print(f"storage backfill {label}")
    if report.note:
        print(f"  {report.note}")
    print(f"  versions: {report.versions_total}, to backfill: {report.to_backfill}")
    print(f"  backfilled: {report.backfilled}, objects written: {report.objects_written}")
    if not report.dry_run:
        for problem in report.problems:
            print(f"  INTEGRITY: {problem}")
        print(
            f"  verified {report.verified_versions} version(s): "
            f"{describe(report.problems) or 'no problems'}"
        )
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
