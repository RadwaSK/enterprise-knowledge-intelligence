"""Unit tests for pure Phase 1 logic: hashing, lifecycle mapping, chunking, change planning."""

import hashlib
from pathlib import Path

import pytest

from app.chunking import Chunk, ChunkingError, chunk_content, validate_chunks
from app.datapack import load_corpus, load_entitlements
from app.hashing import sha256_bytes, sha256_file, sha256_json, sha256_text
from app.ingestion.models import ExistingVersion, SourceVersion, metadata_hash
from app.ingestion.planner import INCREMENTAL, SEED, plan_acl, plan_versions
from app.lifecycle import LIFECYCLE_STATES, normalize_status

# --- hashing ----------------------------------------------------------------------------------


def test_sha256_matches_hashlib_and_file(tmp_path: Path) -> None:
    f = tmp_path / "x.txt"
    f.write_bytes("héllo\n".encode())
    expected = hashlib.sha256("héllo\n".encode()).hexdigest()
    assert sha256_file(f) == expected
    assert sha256_text("héllo\n") == expected


def test_sha256_json_is_order_independent() -> None:
    assert sha256_json({"a": 1, "b": [1, 2]}) == sha256_json({"b": [1, 2], "a": 1})
    assert sha256_json({"a": 1}) != sha256_json({"a": 2})


# --- lifecycle --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "state"),
    [
        ("Current", "active"),
        ("Active", "active"),
        ("Active advisory", "active"),
        ("Open", "active"),
        ("Retired", "retired"),
        ("Unverified", "unverified"),
        (" retired ", "retired"),
    ],
)
def test_supplied_statuses_map(raw: str, state: str) -> None:
    assert normalize_status(raw) == (state, True)
    assert state in LIFECYCLE_STATES


def test_unknown_status_fails_closed_to_pending() -> None:
    assert normalize_status("Approved by the CEO") == ("pending", False)


# --- chunking ---------------------------------------------------------------------------------


def test_chunks_cover_all_text_exactly_for_every_document(data_dir: Path) -> None:
    for record in load_corpus(data_dir):
        chunks = chunk_content(record.content)
        assert [c.ordinal for c in chunks] == list(range(len(chunks)))
        previous_end = 0
        for c in chunks:
            assert record.content[c.char_start : c.char_end] == c.content
            assert c.char_start >= previous_end  # ordered, non-overlapping
            previous_end = c.char_end
        joined = "".join(c.content for c in chunks)
        assert "".join(joined.split()) == "".join(record.content.split())


def test_chunking_is_deterministic(data_dir: Path) -> None:
    for record in load_corpus(data_dir):
        assert chunk_content(record.content) == chunk_content(record.content)


def test_matrix_table_is_not_split(data_dir: Path) -> None:
    matrix = next(r for r in load_corpus(data_dir) if r.document_id == "APX-PROC-MTX-006")
    table = [c for c in chunk_content(matrix.content) if "Annual commitment" in c.content]
    assert len(table) == 1
    for threshold in ("Below USD 50,000", "USD 50,000-249,999", "250,000-999,999", "1,000,000 or"):
        assert threshold in table[0].content
    assert table[0].chunk_type == "structured"


def test_numbered_list_items_do_not_become_headings(data_dir: Path) -> None:
    old = next(r for r in load_corpus(data_dir) if r.version == "2.1")
    labels = [c.section_label for c in chunk_content(old.content)]
    assert "3. Former approval process" in labels
    assert not any(label and label.startswith("4. Legal") for label in labels)


def test_empty_content_rejected() -> None:
    with pytest.raises(ChunkingError):
        chunk_content("  \n \n")


def test_validate_chunks_accepts_real_chunks_and_rejects_tampered_ones(data_dir: Path) -> None:
    for record in load_corpus(data_dir):
        validate_chunks(record.content, chunk_content(record.content))
    content = "Heading" + chr(10) + "body one" + chr(10) + "body two"
    good = [
        Chunk(0, "prose", None, 0, 7, "Heading"),
        Chunk(1, "prose", None, 8, len(content), content[8:]),
    ]
    validate_chunks(content, good)
    for bad in (
        [Chunk(0, "prose", None, 0, 7, "Headinx")],  # text differs from the claimed span
        [Chunk(1, "prose", None, 0, 7, "Heading")],  # ordinal
        [
            Chunk(0, "prose", None, 0, 7, "Heading"),
            Chunk(1, "prose", None, 5, len(content), content[5:]),
        ],
        [Chunk(0, "prose", None, 0, 999, content)],  # out of bounds
    ):
        with pytest.raises(ChunkingError):
            validate_chunks(content, bad)


# --- planner ----------------------------------------------------------------------------------


def _src(
    doc: str = "D-1",
    ver: str = "1.0",
    status: str = "Current",
    *,
    content: str | None = None,
    original: bytes = b"original bytes",
    **over: object,
) -> SourceVersion:
    metadata = {
        "title": "T",
        "source_status": status,
        "effective_date": "2026-01-01",
        "classification": "INTERNAL",
        "allowed_groups": ["all_employees"],
        **over,
    }
    text_ = f"body of {doc} {ver}" if content is None else content
    return SourceVersion(
        doc,
        ver,
        text_,
        sha256_text(text_),
        sha256_bytes(original),
        Path("x.pdf"),
        "corpus/public/x.pdf",
        "pdf",
        metadata,
    )


def _stored(src: SourceVersion, lifecycle: str = "active", **over: object) -> ExistingVersion:
    fields = {
        "version_id": 1,
        "key": src.key,
        "content_sha256": src.content_sha256,
        "original_sha256": src.original_sha256,
        "metadata": dict(src.metadata),
        "lifecycle_state": lifecycle,
        "source_presence": "present",
        "ingestion_status": "indexed",
        "source_uri": f"local://documents/{src.document_id}/v{src.version}/original.pdf",
        "normalized_text_uri": f"local://documents/{src.document_id}/v{src.version}/normalized.txt",
        **over,
    }
    return ExistingVersion(**fields)  # type: ignore[arg-type]


def test_seed_uses_supplied_status_but_incremental_never_activates() -> None:
    seed = plan_versions([_src()], {}, SEED)
    assert seed.new[0].lifecycle_state == "active" and not seed.new[0].activation_blocked
    later = plan_versions([_src()], {}, INCREMENTAL)
    assert later.new[0].lifecycle_state == "pending" and later.new[0].activation_blocked
    retired = plan_versions([_src(status="Retired")], {}, INCREMENTAL)
    assert retired.new[0].lifecycle_state == "retired"  # narrowing states are not blocked


def test_unchanged_changed_missing() -> None:
    a, b = _src("A"), _src("B")
    changed_b = _src("B", content="different text")
    plan = plan_versions([a, changed_b], {a.key: _stored(a), b.key: _stored(b)}, INCREMENTAL)
    assert plan.unchanged == [a.key]
    assert [(c.key, c.kind) for c in plan.conflicts] == [(b.key, "normalized")]
    gone = _src("C")
    plan = plan_versions(
        [a], {a.key: _stored(a), gone.key: _stored(gone, version_id=2)}, INCREMENTAL
    )
    assert [m.key for m in plan.missing] == [gone.key]


def test_changed_original_bytes_conflict_even_if_normalized_text_is_identical() -> None:
    old = _src()
    swapped = _src(original=b"a different pdf")
    plan = plan_versions([swapped], {old.key: _stored(old)}, INCREMENTAL)
    assert [(c.key, c.kind) for c in plan.conflicts] == [(old.key, "original")]
    assert not plan.unchanged and not plan.metadata_updates


def test_non_indexed_versions_are_retried_not_reprocessed_when_indexed() -> None:
    src = _src()
    assert plan_versions([src], {src.key: _stored(src)}, INCREMENTAL).unchanged == [src.key]
    for status in ("failed", "pending"):
        plan = plan_versions([src], {src.key: _stored(src, ingestion_status=status)}, INCREMENTAL)
        assert [r.key for r in plan.retry] == [src.key] and not plan.unchanged


def test_metadata_only_change_applied_and_activation_blocked() -> None:
    old = _src(status="Retired")
    stored = _stored(old, lifecycle="retired")
    reactivated = _src(status="Current", title="New title")
    plan = plan_versions([reactivated], {old.key: stored}, INCREMENTAL)
    (update,) = plan.metadata_updates
    assert set(update.applied) == {"title"}
    assert set(update.blocked) == {"source_status"}
    assert update.new_lifecycle_state == "retired"
    assert update.new_metadata["source_status"] == "Retired"  # blocked change not applied


def test_narrowing_status_change_is_applied() -> None:
    old = _src(status="Current")
    plan = plan_versions([_src(status="Retired")], {old.key: _stored(old)}, INCREMENTAL)
    (update,) = plan.metadata_updates
    assert update.new_lifecycle_state == "retired" and not update.blocked


def test_metadata_hash_changes_with_acl_fields() -> None:
    base = _src().metadata
    assert metadata_hash(base) != metadata_hash({**base, "allowed_groups": ["hr_investigations"]})
    assert metadata_hash(base) != metadata_hash({**base, "classification": "SECRET"})


def test_acl_plan_is_empty_when_stored_state_matches(data_dir: Path) -> None:
    ent = load_entitlements(data_dir)
    rules = {(r.rule_id, r.classification, g) for r in ent.rules for g in r.allow_groups}
    overrides = {
        (o.document_id, g, e)
        for o in ent.document_overrides
        for e, gs in (("allow", o.allow_groups), ("deny", o.deny_groups))
        for g in gs
    }
    assert not plan_acl(ent, rules, overrides).changed
    revoked = plan_acl(ent, rules, overrides | {("APX-HR-CASE-778", "sales", "allow")})
    assert revoked.overrides_remove == {("APX-HR-CASE-778", "sales", "allow")}
