"""Phase 0 smoke checks: supplied pack is intact and the validator catches corruption."""

import json
from pathlib import Path

from app.datapack import (
    load_corpus,
    load_entitlements,
    load_identities,
    load_manifest,
    validate_pack,
)


def _rewrite_jsonl(path: Path, mutate) -> None:  # type: ignore[no-untyped-def]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    out = "\n".join(json.dumps(r) for r in mutate(rows)) + "\n"
    path.write_text(out, encoding="utf-8")


# --- supplied pack -----------------------------------------------------------------------


def test_supplied_pack_validates(data_dir: Path) -> None:
    report = validate_pack(data_dir)
    assert report.problems == []
    assert report.ok


def test_known_pack_facts(data_dir: Path) -> None:
    records = load_corpus(data_dir)
    assert len(records) == 8
    assert len({r.document_id for r in records}) == 7
    versions = {r.version: r.status for r in records if r.document_id == "APX-PROC-POL-014"}
    assert versions == {"2.1": "Retired", "3.0": "Current"}


def test_access_files_load(data_dir: Path) -> None:
    ids = {u.user_id for u in load_identities(data_dir).users}
    assert ids == {"u-eng-104", "u-hr-207", "u-proc-310"}
    ent = load_entitlements(data_dir)
    assert ent.default_rule == "deny"
    assert [o.document_id for o in ent.document_overrides] == ["APX-HR-CASE-778"]
    assert len(load_manifest(data_dir).documents) == 8


# --- validator catches corruption ----------------------------------------------------------


def test_missing_required_file(pack_copy: Path) -> None:
    (pack_copy / "access" / "entitlements.json").unlink()
    report = validate_pack(pack_copy)
    assert "required file missing: access/entitlements.json" in report.problems


def test_invalid_jsonl_line_is_reported(pack_copy: Path) -> None:
    path = pack_copy / "normalized" / "corpus.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "{not json}\n", encoding="utf-8")
    report = validate_pack(pack_copy)
    assert any("schema/parse error" in p for p in report.problems)


def test_duplicate_document_version_detected(pack_copy: Path) -> None:
    path = pack_copy / "normalized" / "corpus.jsonl"
    _rewrite_jsonl(path, lambda rows: [*rows, rows[0]])
    report = validate_pack(pack_copy)
    assert any("duplicate (document_id, version) in corpus" in p for p in report.problems)


def test_same_id_different_version_is_not_a_duplicate(data_dir: Path) -> None:
    report = validate_pack(data_dir)
    assert not any("duplicate" in p for p in report.problems)
    assert any("APX-PROC-POL-014 has multiple versions" in n for n in report.notes)


def test_manifest_corpus_metadata_mismatch(pack_copy: Path) -> None:
    path = pack_copy / "normalized" / "corpus.jsonl"

    def mutate(rows: list[dict]) -> list[dict]:  # type: ignore[type-arg]
        rows[0]["status"] = "Retired"
        return rows

    _rewrite_jsonl(path, mutate)
    report = validate_pack(pack_copy)
    assert any("mismatch" in p and "status" in p for p in report.problems)


def test_corpus_record_missing_from_manifest(pack_copy: Path) -> None:
    path = pack_copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["documents"].pop()
    path.write_text(json.dumps(manifest), encoding="utf-8")
    report = validate_pack(pack_copy)
    assert any("in corpus but not manifest" in p for p in report.problems)


def test_checksum_mismatch_detected(pack_copy: Path) -> None:
    path = pack_copy / "normalized" / "corpus.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    report = validate_pack(pack_copy)
    assert "checksum mismatch: normalized/corpus.jsonl" in report.problems


def test_checksum_path_traversal_rejected(pack_copy: Path) -> None:
    sums = pack_copy / "checksums.sha256"
    sums.write_text(sums.read_text(encoding="utf-8") + f"{'0' * 64}  ../outside.txt\n")
    report = validate_pack(pack_copy)
    assert any("path escapes data dir" in p for p in report.problems)


def test_non_deny_default_rule_is_a_problem(pack_copy: Path) -> None:
    path = pack_copy / "access" / "entitlements.json"
    ent = json.loads(path.read_text(encoding="utf-8"))
    ent["default_rule"] = "allow"
    path.write_text(json.dumps(ent), encoding="utf-8")
    report = validate_pack(pack_copy)
    assert any("default_rule" in p for p in report.problems)


def test_override_for_unknown_document(pack_copy: Path) -> None:
    path = pack_copy / "access" / "entitlements.json"
    ent = json.loads(path.read_text(encoding="utf-8"))
    ent["document_overrides"].append({"document_id": "APX-NOPE-1", "allow_groups": []})
    path.write_text(json.dumps(ent), encoding="utf-8")
    report = validate_pack(pack_copy)
    assert any("unknown document_id" in p for p in report.problems)
