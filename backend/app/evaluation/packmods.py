"""Modify a *copy* of the assessment pack for evaluation scenarios (never the supplied pack)."""

import json
import shutil
from pathlib import Path

from app.hashing import sha256_file

TEMPLATE_ORIGINAL = "corpus/public/APX-HR-POL-003_Employee_Leave_Policy_v4_2.docx"


def rewrite_checksums(pack: Path) -> None:
    lines = []
    for path in sorted(p for p in pack.rglob("*") if p.is_file()):
        rel = path.relative_to(pack).as_posix()
        if rel != "checksums.sha256":
            lines.append(f"{sha256_file(path)}  {rel}")
    (pack / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_document(
    pack: Path,
    *,
    doc_id: str,
    version: str,
    content: str,
    status: str = "Current",
    classification: str = "INTERNAL",
    groups: tuple[str, ...] = ("all_employees",),
    effective_date: str = "2026-09-01",
    title: str = "Evaluation Document",
) -> None:
    """Append a record to corpus and manifest (with a copied original file) and fix checksums."""
    rel = f"corpus/public/{doc_id}_v{version}.docx"
    shutil.copy(pack / TEMPLATE_ORIGINAL, pack / rel)
    meta = {
        "document_id": doc_id,
        "title": title,
        "version": version,
        "status": status,
        "effective_date": effective_date,
        "classification": classification,
        "allowed_groups": list(groups),
    }
    corpus = pack / "normalized" / "corpus.jsonl"
    record = {"schema_version": "1.0", **meta, "source_path": rel, "content": content}
    with corpus.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest_path = pack / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["documents"].append({**meta, "path": rel})
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rewrite_checksums(pack)
