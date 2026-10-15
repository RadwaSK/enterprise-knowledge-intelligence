"""Managed document storage (local object-store layer)."""

from pathlib import Path

from app.config import Settings, get_settings
from app.storage.documents import (
    DocumentStorage,
    ImmutableObjectError,
    InvalidUriError,
    LocalDocumentStorage,
    ObjectNotFoundError,
    StorageConfigError,
    StorageError,
    StorageIntegrityError,
    StoredObject,
    document_uris,
    parse_uri,
)

__all__ = [
    "DocumentStorage",
    "ImmutableObjectError",
    "InvalidUriError",
    "LocalDocumentStorage",
    "ObjectNotFoundError",
    "StorageConfigError",
    "StorageError",
    "StorageIntegrityError",
    "StoredObject",
    "document_uris",
    "get_storage",
    "parse_uri",
]


def get_storage(settings: Settings | None = None, root: Path | None = None) -> LocalDocumentStorage:
    """Storage rooted at STORAGE_DIR (or `root`), refusing to overlap the supplied data dir."""
    settings = settings or get_settings()
    return LocalDocumentStorage(root or settings.storage_dir, forbidden_roots=(settings.data_dir,))
