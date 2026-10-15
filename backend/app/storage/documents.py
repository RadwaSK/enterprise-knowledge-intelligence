"""Managed document storage: an object-store-style abstraction with a local filesystem adapter.

Objects are addressed by URIs such as `local://documents/APX-PROC-POL-014/v3.0/normalized.txt`,
never by filesystem paths. Objects are write-once: `put` of identical bytes is a no-op, `put` of
different bytes under an existing URI raises `ImmutableObjectError` and leaves the object alone.
The storage root is private to the application; nothing here is served over HTTP.
"""

import os
import re
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.hashing import sha256_bytes, sha256_file

SCHEME = "local://"
NAMESPACE = "documents"
ORIGINAL_STEM = "original"
NORMALIZED_NAME = "normalized.txt"

_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_EXT_RE = re.compile(r"^[a-z0-9]{1,8}$")
_RESERVED_RE = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$", re.IGNORECASE)
_MAX_SEGMENT = 128


class StorageError(Exception):
    """Base class for storage failures."""


class StorageConfigError(StorageError):
    """The storage location is unsafe or unusable."""


class InvalidUriError(StorageError):
    """The URI is malformed or would escape the storage root."""


class ObjectNotFoundError(StorageError):
    """No object exists at the URI."""


class ImmutableObjectError(StorageError):
    """An object already exists at the URI with different content; it was not modified."""


class StorageIntegrityError(StorageError):
    """Stored bytes do not match the expected SHA-256."""


@dataclass(frozen=True)
class StoredObject:
    uri: str
    sha256: str
    size: int
    created: bool  # False when identical bytes were already stored


class DocumentStorage(Protocol):
    def put(self, uri: str, data: bytes) -> StoredObject: ...

    def get(self, uri: str) -> bytes: ...

    def exists(self, uri: str) -> bool: ...

    def sha256(self, uri: str) -> str: ...

    def verify(self, uri: str, expected_sha256: str) -> None: ...


def _check_segment(segment: str) -> None:
    if (
        not _SEGMENT_RE.match(segment)
        or len(segment) > _MAX_SEGMENT
        or segment.endswith(".")
        or _RESERVED_RE.match(segment)
    ):
        raise InvalidUriError(f"invalid storage path segment: {segment!r}")


def parse_uri(uri: str) -> tuple[str, ...]:
    """Validate a storage URI and return its path segments (without scheme)."""
    if not uri.startswith(SCHEME):
        raise InvalidUriError("storage URI must start with 'local://'")
    segments = tuple(uri[len(SCHEME) :].split("/"))
    if len(segments) < 2 or segments[0] != NAMESPACE:
        raise InvalidUriError(f"storage URI must be under '{NAMESPACE}/'")
    for segment in segments:
        _check_segment(segment)
    return segments


def document_uris(document_id: str, version: str, original_extension: str) -> tuple[str, str]:
    """Canonical (original URI, normalized-text URI) for one document version."""
    ext = original_extension.lower().lstrip(".")
    if not _EXT_RE.match(ext):
        raise InvalidUriError(f"unsupported original file extension: {original_extension!r}")
    if not version:
        raise InvalidUriError("version must not be empty")
    _check_segment(document_id)  # each part must be exactly one safe path segment
    _check_segment(f"v{version}")
    base = f"{SCHEME}{NAMESPACE}/{document_id}/v{version}"
    original = f"{base}/{ORIGINAL_STEM}.{ext}"
    normalized = f"{base}/{NORMALIZED_NAME}"
    parse_uri(original)  # validates document_id and version segments
    parse_uri(normalized)
    return original, normalized


class LocalDocumentStorage:
    """Filesystem adapter. Writes are atomic (temp file + hard link) and never overwrite."""

    def __init__(self, root: Path, *, forbidden_roots: tuple[Path, ...] = ()) -> None:
        resolved = root.resolve()
        for forbidden in forbidden_roots:
            other = forbidden.resolve()
            if (
                resolved == other
                or resolved.is_relative_to(other)
                or other.is_relative_to(resolved)
            ):
                raise StorageConfigError(
                    "storage directory must be separate from the supplied data directory"
                )
        self._root = resolved
        self._staging = resolved / ".staging"

    @property
    def root(self) -> Path:
        return self._root

    def resolve(self, uri: str) -> Path:
        """Filesystem path for a URI, guaranteed to lie inside the storage root."""
        segments = parse_uri(uri)
        path = (self._root.joinpath(*segments)).resolve()
        if not path.is_relative_to(self._root) or path == self._root:
            raise InvalidUriError("storage URI resolves outside the storage root")
        return path

    def exists(self, uri: str) -> bool:
        return self.resolve(uri).is_file()

    def get(self, uri: str) -> bytes:
        path = self.resolve(uri)
        try:
            return path.read_bytes()
        except FileNotFoundError as exc:
            raise ObjectNotFoundError(f"no object at {uri}") from exc

    def sha256(self, uri: str) -> str:
        path = self.resolve(uri)
        try:
            return sha256_file(path)
        except FileNotFoundError as exc:
            raise ObjectNotFoundError(f"no object at {uri}") from exc

    def verify(self, uri: str, expected_sha256: str) -> None:
        actual = self.sha256(uri)
        if actual != expected_sha256.strip().lower():
            raise StorageIntegrityError(f"SHA-256 mismatch for {uri}")

    def put(self, uri: str, data: bytes) -> StoredObject:
        path = self.resolve(uri)
        digest = sha256_bytes(data)
        if path.exists():
            return self._existing(uri, path, digest, len(data))
        path.parent.mkdir(parents=True, exist_ok=True)
        self._staging.mkdir(parents=True, exist_ok=True)
        tmp = self._staging / f"{uuid.uuid4().hex}.tmp"
        try:
            with tmp.open("wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            try:
                os.link(tmp, path)  # atomic publish; fails if the target appeared meanwhile
            except FileExistsError:
                return self._existing(uri, path, digest, len(data))
            except OSError as exc:
                raise StorageError(f"could not publish object {uri}: {exc.strerror}") from exc
        finally:
            tmp.unlink(missing_ok=True)
        path.chmod(stat.S_IREAD)  # defence in depth; the API itself never overwrites
        return StoredObject(uri, digest, len(data), created=True)

    @staticmethod
    def _existing(uri: str, path: Path, digest: str, size: int) -> StoredObject:
        if sha256_file(path) != digest:
            raise ImmutableObjectError(f"object already exists with different content: {uri}")
        return StoredObject(uri, digest, size, created=False)
