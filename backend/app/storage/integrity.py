"""Read-only consistency checks between PostgreSQL rows and managed storage objects.

Used by `python -m app.ingestion --verify`, the storage backfill and the migration gate that
precedes dropping the legacy `content` column. Problems carry codes and keys only, never text.
"""

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Connection, text

from app.hashing import sha256_text
from app.storage.documents import (
    DocumentStorage,
    InvalidUriError,
    ObjectNotFoundError,
    StorageError,
    document_uris,
)

Key = tuple[str, str]


@dataclass(frozen=True)
class IntegrityProblem:
    key: Key
    code: str  # see CODES

    def __str__(self) -> str:
        return f"{self.key[0]} v{self.key[1]}: {self.code}"


CODES = (
    "not_backfilled",
    "uri_mismatch",
    "object_missing",
    "original_hash_mismatch",
    "normalized_hash_mismatch",
    "bad_encoding",
    "db_content_mismatch",
    "no_chunks",
    "chunk_ordinals",
    "chunk_offsets",
    "chunk_coverage",
)


@dataclass
class ChunkRow:
    ordinal: int
    char_start: int
    char_end: int
    content: str
    content_sha256: str


@dataclass
class VersionRecord:
    version_id: int
    key: Key
    source_uri: str | None
    normalized_text_uri: str | None
    content_sha256: str
    original_sha256: str | None
    ingestion_status: str
    db_content: str | None = None  # only while the legacy column exists
    chunks: list[ChunkRow] = field(default_factory=list)


_VERSION_SQL = """
    SELECT v.version_id, v.document_id, v.version, v.source_uri, v.normalized_text_uri,
           v.content_sha256, v.original_sha256, v.ingestion_status{extra}
    FROM document_versions v ORDER BY v.document_id, v.version
"""


def load_version_records(
    conn: Connection, *, include_db_content: bool = False
) -> list[VersionRecord]:
    # Only the legacy-column variant selects `content`; both queries are constants.
    sql = _VERSION_SQL.format(extra=", v.content AS db_content" if include_db_content else "")
    rows = conn.execute(text(sql)).mappings()
    records = {
        r["version_id"]: VersionRecord(
            r["version_id"],
            (r["document_id"], r["version"]),
            r["source_uri"],
            r["normalized_text_uri"],
            r["content_sha256"].strip(),
            r["original_sha256"].strip() if r["original_sha256"] else None,
            r["ingestion_status"],
            r["db_content"] if include_db_content else None,
        )
        for r in rows
    }
    for c in conn.execute(
        text(
            "SELECT version_id, ordinal, char_start, char_end, content, content_sha256 "
            "FROM document_chunks ORDER BY version_id, ordinal"
        )
    ).mappings():
        records[c["version_id"]].chunks.append(
            ChunkRow(
                c["ordinal"],
                c["char_start"],
                c["char_end"],
                c["content"],
                c["content_sha256"].strip(),
            )
        )
    return list(records.values())


def check_chunk_spans(content: str, chunks: list[ChunkRow]) -> list[str]:
    """Codes for chunk problems against the exact normalized text."""
    problems: list[str] = []
    if [c.ordinal for c in chunks] != list(range(len(chunks))):
        problems.append("chunk_ordinals")
    previous_end = 0
    for c in chunks:
        in_bounds = 0 <= c.char_start < c.char_end <= len(content)
        if (
            not in_bounds
            or c.char_start < previous_end
            or content[c.char_start : c.char_end] != c.content
            or sha256_text(c.content) != c.content_sha256
        ):
            problems.append("chunk_offsets")
            break
        previous_end = c.char_end
    if "chunk_offsets" not in problems and "".join("".join(c.content.split()) for c in chunks) != (
        "".join(content.split())
    ):
        problems.append("chunk_coverage")
    return problems


def verify_version(storage: DocumentStorage, record: VersionRecord) -> list[IntegrityProblem]:
    key = record.key
    if not record.source_uri or not record.normalized_text_uri or not record.original_sha256:
        return [IntegrityProblem(key, "not_backfilled")]
    try:
        extension = record.source_uri.rsplit(".", 1)[-1]
        expected_source, expected_normalized = document_uris(key[0], key[1], extension)
    except (InvalidUriError, IndexError):
        return [IntegrityProblem(key, "uri_mismatch")]
    if (record.source_uri, record.normalized_text_uri) != (expected_source, expected_normalized):
        return [IntegrityProblem(key, "uri_mismatch")]

    problems: list[IntegrityProblem] = []
    try:
        original_ok = storage.sha256(record.source_uri) == record.original_sha256
        normalized_bytes = storage.get(record.normalized_text_uri)
    except ObjectNotFoundError:
        return [IntegrityProblem(key, "object_missing")]
    except StorageError:
        return [IntegrityProblem(key, "uri_mismatch")]
    if not original_ok:
        problems.append(IntegrityProblem(key, "original_hash_mismatch"))
    try:
        normalized_text = normalized_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return [*problems, IntegrityProblem(key, "bad_encoding")]
    if sha256_text(normalized_text) != record.content_sha256:
        return [*problems, IntegrityProblem(key, "normalized_hash_mismatch")]
    if record.db_content is not None and record.db_content != normalized_text:
        problems.append(IntegrityProblem(key, "db_content_mismatch"))
    if record.ingestion_status == "indexed":
        if not record.chunks:
            problems.append(IntegrityProblem(key, "no_chunks"))
        problems.extend(
            IntegrityProblem(key, code)
            for code in check_chunk_spans(normalized_text, record.chunks)
        )
    return problems


def verify_storage(
    conn: Connection, storage: DocumentStorage, *, include_db_content: bool = False
) -> tuple[int, list[IntegrityProblem]]:
    """Check every stored version (read-only; the caller owns the transaction)."""
    records = load_version_records(conn, include_db_content=include_db_content)
    problems: list[IntegrityProblem] = []
    for record in records:
        problems.extend(verify_version(storage, record))
    return len(records), problems


def describe(problems: list[IntegrityProblem]) -> dict[str, Any]:
    by_code: dict[str, int] = {}
    for problem in problems:
        by_code[problem.code] = by_code.get(problem.code, 0) + 1
    return by_code
