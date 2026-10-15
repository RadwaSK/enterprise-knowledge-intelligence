"""Read-only schema loading and integrity validation for the supplied assessment pack.

Nothing here writes to the data directory. Validation reports problems instead of raising,
so callers (tests, CLI) can see every inconsistency at once.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from app.config import get_settings

REQUIRED_FILES = (
    "README.md",
    "manifest.json",
    "checksums.sha256",
    "access/identities.json",
    "access/entitlements.json",
    "normalized/corpus.jsonl",
)

# Metadata fields that must agree between manifest.json and corpus.jsonl.
RECONCILED_FIELDS = (
    "title",
    "status",
    "effective_date",
    "classification",
    "allowed_groups",
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Identity(_Strict):
    user_id: str
    display_name: str
    department: str
    roles: list[str]
    groups: list[str]


class IdentityFile(_Strict):
    schema_version: str
    users: list[Identity]


class ClassificationRule(_Strict):
    rule_id: str
    classification: str
    allow_groups: list[str]


class DocumentOverride(_Strict):
    document_id: str
    allow_groups: list[str] = []
    deny_groups: list[str] = []


class Entitlements(_Strict):
    schema_version: str
    default_rule: str
    rules: list[ClassificationRule]
    document_overrides: list[DocumentOverride]


class ManifestDocument(_Strict):
    document_id: str
    title: str
    version: str
    status: str
    effective_date: str
    classification: str
    allowed_groups: list[str]
    path: str


class Manifest(_Strict):
    schema_version: str
    documents: list[ManifestDocument]


class CorpusRecord(_Strict):
    schema_version: str
    document_id: str
    title: str
    version: str
    status: str
    effective_date: str
    classification: str
    allowed_groups: list[str]
    source_path: str
    content: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.document_id, self.version)


class PackReport(BaseModel):
    """Outcome of validating the pack. `problems` empty means all checks passed."""

    problems: list[str] = []
    notes: list[str] = []
    record_count: int = 0
    distinct_document_ids: int = 0

    @property
    def ok(self) -> bool:
        return not self.problems


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_identities(data_dir: Path) -> IdentityFile:
    return IdentityFile.model_validate(_read_json(data_dir / "access" / "identities.json"))


def load_entitlements(data_dir: Path) -> Entitlements:
    return Entitlements.model_validate(_read_json(data_dir / "access" / "entitlements.json"))


def load_manifest(data_dir: Path) -> Manifest:
    return Manifest.model_validate(_read_json(data_dir / "manifest.json"))


def load_corpus(data_dir: Path) -> list[CorpusRecord]:
    """Parse corpus.jsonl; raises ValueError naming the offending line on bad input."""
    records: list[CorpusRecord] = []
    path = data_dir / "normalized" / "corpus.jsonl"
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                records.append(CorpusRecord.model_validate_json(line))
            except ValidationError as exc:
                fields = sorted({".".join(map(str, e["loc"])) for e in exc.errors()})
                raise ValueError(f"{path.name} line {lineno}: invalid fields {fields}") from exc
    return records


def safe_join(data_dir: Path, relative: str) -> Path | None:
    """Resolve `relative` under data_dir; None if it escapes the directory."""
    root = data_dir.resolve()
    target = (root / relative).resolve()
    return target if target.is_relative_to(root) else None


def _check_checksums(data_dir: Path, problems: list[str]) -> None:
    sums = data_dir / "checksums.sha256"
    for lineno, line in enumerate(sums.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            problems.append(f"checksums.sha256 line {lineno}: malformed")
            continue
        expected, rel = parts[0], parts[1].strip().lstrip("*")
        target = safe_join(data_dir, rel)
        if target is None:
            problems.append(f"checksums.sha256 line {lineno}: path escapes data dir")
        elif not target.is_file():
            problems.append(f"checksum target missing: {rel}")
        elif hashlib.sha256(target.read_bytes()).hexdigest() != expected.lower():
            problems.append(f"checksum mismatch: {rel}")


def _check_access(
    identities: IdentityFile,
    entitlements: Entitlements,
    records: list[CorpusRecord],
    problems: list[str],
    notes: list[str],
) -> None:
    if entitlements.default_rule != "deny":
        problems.append(
            f"entitlements default_rule is {entitlements.default_rule!r}, expected 'deny'"
        )
    user_ids = [u.user_id for u in identities.users]
    for uid, n in Counter(user_ids).items():
        if n > 1:
            problems.append(f"duplicate user_id: {uid}")
    known_groups = {g for u in identities.users for g in u.groups}
    rule_classes = {r.classification for r in entitlements.rules}
    rule_groups = {g for r in entitlements.rules for g in r.allow_groups}
    override_groups = {
        g for o in entitlements.document_overrides for g in (*o.allow_groups, *o.deny_groups)
    }
    for group in sorted((rule_groups | override_groups) - known_groups):
        notes.append(f"group {group!r} in entitlements is held by no supplied identity")
    doc_ids = {r.document_id for r in records}
    for o in entitlements.document_overrides:
        if o.document_id not in doc_ids:
            problems.append(f"override references unknown document_id: {o.document_id}")
        if set(o.allow_groups) & set(o.deny_groups):
            problems.append(f"override for {o.document_id} lists a group as both allow and deny")
    for cls in sorted({r.classification for r in records} - rule_classes):
        notes.append(f"classification {cls!r} has no classification rule (default deny applies)")


def validate_pack(data_dir: Path) -> PackReport:
    """Run all Phase 0 smoke checks against the pack at data_dir (read-only)."""
    report = PackReport()
    problems, notes = report.problems, report.notes

    missing = [f for f in REQUIRED_FILES if not (data_dir / f).is_file()]
    if missing:
        problems.extend(f"required file missing: {f}" for f in missing)
        return report

    try:
        identities = load_identities(data_dir)
        entitlements = load_entitlements(data_dir)
        manifest = load_manifest(data_dir)
        records = load_corpus(data_dir)
    except (ValidationError, ValueError) as exc:
        problems.append(f"schema/parse error: {type(exc).__name__}: {exc}".splitlines()[0])
        return report

    report.record_count = len(records)
    report.distinct_document_ids = len({r.document_id for r in records})

    for label, keys in (
        ("corpus", [r.key for r in records]),
        ("manifest", [(d.document_id, d.version) for d in manifest.documents]),
    ):
        for key, n in Counter(keys).items():
            if n > 1:
                problems.append(f"duplicate (document_id, version) in {label}: {key}")

    multi = [d for d, n in Counter(r.document_id for r in records).items() if n > 1]
    for doc_id in multi:
        versions = sorted(r.version for r in records if r.document_id == doc_id)
        notes.append(f"{doc_id} has multiple versions: {versions}")

    by_key = {r.key: r for r in records}
    manifest_by_key = {(d.document_id, d.version): d for d in manifest.documents}
    for key in sorted(by_key.keys() - manifest_by_key.keys()):
        problems.append(f"in corpus but not manifest: {key}")
    for key in sorted(manifest_by_key.keys() - by_key.keys()):
        problems.append(f"in manifest but not corpus: {key}")
    for key in sorted(by_key.keys() & manifest_by_key.keys()):
        rec, man = by_key[key], manifest_by_key[key]
        for field in RECONCILED_FIELDS:
            if getattr(rec, field) != getattr(man, field):
                problems.append(f"manifest/corpus mismatch for {key}: {field}")
        if rec.source_path != man.path:
            problems.append(f"manifest/corpus mismatch for {key}: path")
        target = safe_join(data_dir, man.path)
        if target is None or not target.is_file():
            problems.append(f"original file missing or outside data dir for {key}")
        if not rec.content.strip():
            problems.append(f"empty content for {key}")

    _check_access(identities, entitlements, records, problems, notes)
    _check_checksums(data_dir, problems)
    return report


def main() -> int:
    data_dir = get_settings().data_dir
    report = validate_pack(data_dir)
    print(f"data dir: {data_dir}")
    print(f"records: {report.record_count} ({report.distinct_document_ids} distinct document_ids)")
    for note in report.notes:
        print(f"note: {note}")
    for problem in report.problems:
        print(f"PROBLEM: {problem}", file=sys.stderr)
    print("OK" if report.ok else f"FAILED ({len(report.problems)} problems)")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
