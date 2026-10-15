"""Plain data types shared by the ingestion planner, repository and runner."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.datapack import CorpusRecord, safe_join
from app.hashing import sha256_file, sha256_json, sha256_text

Key = tuple[str, str]  # (document_id, version)

# Metadata fields compared on re-ingestion. "allowed_groups" is stored as a sorted list.
# Where the original file sits inside the supplied pack is not metadata: the managed copy is
# addressed by `source_uri`, which is derived from (document_id, version).
METADATA_FIELDS = (
    "title",
    "source_status",
    "effective_date",
    "classification",
    "allowed_groups",
)
# Changes to these are applied with a value-bearing audit event; others log field names only.
SECURITY_FIELDS = ("classification", "source_status", "allowed_groups")


def metadata_hash(metadata: dict[str, Any]) -> str:
    return sha256_json({name: metadata[name] for name in METADATA_FIELDS})


@dataclass(frozen=True)
class SourceVersion:
    """One document version as supplied by the normalized corpus and its original file."""

    document_id: str
    version: str
    content: str
    content_sha256: str  # SHA-256 of the UTF-8 normalized text
    original_sha256: str  # SHA-256 of the original file's exact bytes
    original_file: Path  # absolute path inside the supplied pack (read-only input)
    origin_path: str  # pack-relative path, recorded in the audit trail only
    original_extension: str
    metadata: dict[str, Any]

    @property
    def key(self) -> Key:
        return (self.document_id, self.version)

    @classmethod
    def from_record(cls, record: CorpusRecord, data_dir: Path) -> "SourceVersion":
        original = safe_join(data_dir, record.source_path)
        if original is None or not original.is_file():
            raise FileNotFoundError(f"original file missing for {record.key}")
        metadata: dict[str, Any] = {
            "title": record.title,
            "source_status": record.status,
            "effective_date": record.effective_date,
            "classification": record.classification,
            "allowed_groups": sorted(set(record.allowed_groups)),
        }
        return cls(
            record.document_id,
            record.version,
            record.content,
            sha256_text(record.content),
            sha256_file(original),
            original,
            record.source_path,
            original.suffix.lower().lstrip("."),
            metadata,
        )


@dataclass(frozen=True)
class ExistingVersion:
    version_id: int
    key: Key
    content_sha256: str
    original_sha256: str
    metadata: dict[str, Any]
    lifecycle_state: str
    source_presence: str
    ingestion_status: str
    source_uri: str
    normalized_text_uri: str


@dataclass(frozen=True)
class NewVersion:
    source: SourceVersion
    lifecycle_state: str
    activation_blocked: bool  # supplied status mapped to 'active' but activation is not allowed
    status_mapped: bool


@dataclass(frozen=True)
class MetadataUpdate:
    existing: ExistingVersion
    applied: dict[str, tuple[Any, Any]]
    blocked: dict[str, tuple[Any, Any]]
    new_metadata: dict[str, Any]
    new_lifecycle_state: str
    status_mapped: bool


@dataclass(frozen=True)
class ContentConflict:
    """Same (document_id, version) with different bytes; versions are immutable, so rejected.

    `kind` says which hash differs: the normalized text or the original file.
    """

    key: Key
    kind: Literal["normalized", "original"]
    stored_sha256: str
    source_sha256: str


@dataclass(frozen=True)
class AclPlan:
    rules_add: frozenset[tuple[str, str, str]] = frozenset()
    rules_remove: frozenset[tuple[str, str, str]] = frozenset()
    overrides_add: frozenset[tuple[str, str, str]] = frozenset()
    overrides_remove: frozenset[tuple[str, str, str]] = frozenset()

    @property
    def changed(self) -> bool:
        return bool(
            self.rules_add or self.rules_remove or self.overrides_add or self.overrides_remove
        )


@dataclass
class VersionPlan:
    mode: str
    new: list[NewVersion] = field(default_factory=list)
    unchanged: list[Key] = field(default_factory=list)
    metadata_updates: list[MetadataUpdate] = field(default_factory=list)
    conflicts: list[ContentConflict] = field(default_factory=list)
    missing: list[ExistingVersion] = field(default_factory=list)
    restored: list[ExistingVersion] = field(default_factory=list)
    retry: list[ExistingVersion] = field(default_factory=list)  # ingestion_status != 'indexed'
