"""Helpers for building modified copies of the assessment pack in temporary directories."""

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.hashing import sha256_file

Records = list[dict[str, Any]]
Manifest = dict[str, Any]


def rewrite_checksums(pack: Path) -> None:
    """Regenerate checksums.sha256 for every file in the (temporary) pack copy."""
    lines = []
    for path in sorted(p for p in pack.rglob("*") if p.is_file()):
        rel = path.relative_to(pack).as_posix()
        if rel != "checksums.sha256":
            lines.append(f"{sha256_file(path)}  {rel}")
    (pack / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def edit_pack(pack: Path, mutate: Callable[[Records, Manifest], None]) -> None:
    """Apply `mutate` to the corpus records and manifest of a pack copy, keeping checksums valid."""
    corpus_path = pack / "normalized" / "corpus.jsonl"
    manifest_path = pack / "manifest.json"
    records = [json.loads(x) for x in corpus_path.read_text(encoding="utf-8").splitlines() if x]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(records, manifest)
    corpus_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rewrite_checksums(pack)


def replace_original(pack: Path, relative_path: str, data: bytes) -> None:
    """Overwrite an original file in a pack copy and keep checksums.sha256 consistent."""
    (pack / relative_path).write_bytes(data)
    rewrite_checksums(pack)


def find(records: Records, doc_id: str, version: str) -> dict[str, Any]:
    return next(r for r in records if r["document_id"] == doc_id and r["version"] == version)


def set_field(
    records: Records, manifest: Manifest, doc_id: str, version: str, field: str, value: Any
) -> None:
    """Set a metadata field consistently in both corpus and manifest."""
    find(records, doc_id, version)[field] = value
    entry = next(
        d for d in manifest["documents"] if d["document_id"] == doc_id and d["version"] == version
    )
    entry["path" if field == "source_path" else field] = value


def add_document(
    pack: Path,
    records: Records,
    manifest: Manifest,
    *,
    doc_id: str,
    version: str,
    status: str = "Current",
    content: str = "Placeholder policy text.\nSecond line of the placeholder document.",
    classification: str = "INTERNAL",
    groups: tuple[str, ...] = ("all_employees",),
    title: str = "Test Document",
    effective_date: str = "2026-09-01",
) -> None:
    """Append a new record to corpus and manifest, with a copied original file for the path."""
    rel = f"corpus/public/{doc_id}_v{version}.docx"
    shutil.copy(
        pack / "corpus" / "public" / "APX-HR-POL-003_Employee_Leave_Policy_v4_2.docx", pack / rel
    )
    meta = {
        "document_id": doc_id,
        "title": title,
        "version": version,
        "status": status,
        "effective_date": effective_date,
        "classification": classification,
        "allowed_groups": list(groups),
    }
    records.append({"schema_version": "1.0", **meta, "source_path": rel, "content": content})
    manifest["documents"].append({**meta, "path": rel})
