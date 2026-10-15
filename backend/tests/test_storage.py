"""Managed document storage: reads/writes, immutability, URI safety, hash verification."""

import os
import stat
import subprocess
from pathlib import Path

import pytest

from app.hashing import sha256_bytes, sha256_text
from app.storage import (
    ImmutableObjectError,
    InvalidUriError,
    LocalDocumentStorage,
    ObjectNotFoundError,
    StorageConfigError,
    StorageIntegrityError,
    document_uris,
    get_storage,
    parse_uri,
)
from app.storage.integrity import ChunkRow, check_chunk_spans

URI = "local://documents/APX-PROC-POL-014/v3.0/normalized.txt"


# --- URIs -----------------------------------------------------------------------------------


def test_document_uris_follow_the_canonical_layout() -> None:
    assert document_uris("APX-PROC-POL-014", "3.0", "docx") == (
        "local://documents/APX-PROC-POL-014/v3.0/original.docx",
        "local://documents/APX-PROC-POL-014/v3.0/normalized.txt",
    )
    assert document_uris("APX-X-1", "2.1", ".PDF")[0].endswith("/v2.1/original.pdf")


@pytest.mark.parametrize(
    ("document_id", "version", "ext"),
    [
        ("../etc", "1.0", "pdf"),
        ("APX-1", "../1", "pdf"),
        ("APX-1", "1/2", "pdf"),
        ("APX 1", "1.0", "pdf"),
        ("APX-1", "1.0", "p/df"),
        ("APX-1", "1.0", ""),
        ("APX-1", "1.0", "exe;rm"),
        ("APX-1", "", "pdf"),
        ("NUL", "1.0", "pdf"),
        ("APX-1", "1.0.", "pdf"),
        ("a" * 200, "1.0", "pdf"),
    ],
)
def test_unsafe_document_keys_are_rejected(document_id: str, version: str, ext: str) -> None:
    with pytest.raises(InvalidUriError):
        document_uris(document_id, version, ext)


@pytest.mark.parametrize(
    "uri",
    [
        "documents/APX-1/v1/normalized.txt",  # no scheme
        "file:///etc/passwd",
        "local://",
        "local://documents",
        "local://other/APX-1/v1/normalized.txt",  # wrong namespace
        "local://documents/../secret.txt",
        "local://documents/APX-1/../../x",
        "local://documents/APX-1/./x.txt",
        "local://documents//x.txt",
        "local://documents/APX-1\\v1/x.txt",
        "local://documents/C:/Windows/x.txt",
        "local://documents/APX-1/v1/x.txt?x=1",
        "local://documents/APX-1/%2e%2e/x.txt",
        "local://documents/APX-1/v1/ x.txt",
        "/local://documents/x/y",
    ],
)
def test_traversal_and_malformed_uris_are_rejected(uri: str, storage: LocalDocumentStorage) -> None:
    with pytest.raises(InvalidUriError):
        parse_uri(uri)
    for operation in (storage.exists, storage.get, storage.sha256, storage.resolve):
        with pytest.raises(InvalidUriError):
            operation(uri)
    with pytest.raises(InvalidUriError):
        storage.put(uri, b"x")
    assert not any(storage.root.rglob("*")) if storage.root.exists() else True


def test_resolved_paths_stay_inside_the_storage_root(storage: LocalDocumentStorage) -> None:
    path = storage.resolve(URI)
    assert path.is_relative_to(storage.root)
    assert path == storage.root / "documents" / "APX-PROC-POL-014" / "v3.0" / "normalized.txt"


def test_symlink_escape_is_rejected(tmp_path: Path, storage: LocalDocumentStorage) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    (storage.root / "documents").mkdir(parents=True)
    link = storage.root / "documents" / "APX-LINK"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        # Windows without symlink privilege: a directory junction redirects the same way.
        junction = subprocess.run(  # noqa: S603
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)],  # noqa: S607
            capture_output=True,
            check=False,
        )
        if os.name != "nt" or junction.returncode != 0:
            pytest.skip("neither symlinks nor junctions are available on this system")
    with pytest.raises(InvalidUriError):
        storage.resolve("local://documents/APX-LINK/secret.txt")
    with pytest.raises(InvalidUriError):
        storage.get("local://documents/APX-LINK/secret.txt")


def test_storage_must_not_overlap_the_supplied_data_directory(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    for bad in (data, data / "storage", tmp_path):
        with pytest.raises(StorageConfigError):
            LocalDocumentStorage(bad, forbidden_roots=(data,))
    LocalDocumentStorage(tmp_path / "storage", forbidden_roots=(data,))  # sibling is fine


def test_default_storage_is_outside_the_data_directory() -> None:
    storage = get_storage()
    assert not storage.root.is_relative_to(Path(storage.root.anchor) / "data")
    assert storage.root.name == "storage"


# --- reads and writes -----------------------------------------------------------------------


def test_put_get_exists_sha256_roundtrip(storage: LocalDocumentStorage) -> None:
    data = "Policy text — with “quotes”, ünïcode and\nnewlines\n".encode()
    assert not storage.exists(URI)
    stored = storage.put(URI, data)
    assert stored.created and stored.sha256 == sha256_bytes(data) and stored.size == len(data)
    assert storage.exists(URI)
    assert storage.get(URI) == data  # byte-exact, no newline translation
    assert storage.sha256(URI) == sha256_bytes(data)
    assert storage.resolve(URI).read_bytes() == data


def test_missing_object_errors(storage: LocalDocumentStorage) -> None:
    with pytest.raises(ObjectNotFoundError):
        storage.get(URI)
    with pytest.raises(ObjectNotFoundError):
        storage.sha256(URI)
    with pytest.raises(ObjectNotFoundError):
        storage.verify(URI, "0" * 64)


def test_put_is_idempotent_for_identical_bytes(storage: LocalDocumentStorage) -> None:
    first = storage.put(URI, b"same bytes")
    inode = storage.resolve(URI).stat().st_ino
    second = storage.put(URI, b"same bytes")
    assert first.created and not second.created and second.sha256 == first.sha256
    assert storage.resolve(URI).stat().st_ino == inode


def test_put_never_overwrites_different_bytes(storage: LocalDocumentStorage) -> None:
    storage.put(URI, b"original")
    with pytest.raises(ImmutableObjectError):
        storage.put(URI, b"tampered")
    assert storage.get(URI) == b"original"


def test_objects_are_marked_read_only_and_no_staging_files_remain(
    storage: LocalDocumentStorage,
) -> None:
    storage.put(URI, b"data")
    assert not storage.resolve(URI).stat().st_mode & stat.S_IWRITE
    assert list((storage.root / ".staging").iterdir()) == []
    with pytest.raises(OSError):  # the OS also refuses an in-place write
        storage.resolve(URI).write_bytes(b"x")
    assert storage.get(URI) == b"data"


def test_failed_publish_leaves_no_partial_object(
    storage: LocalDocumentStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_link(src: object, dst: object) -> None:
        raise OSError(1, "simulated failure")

    monkeypatch.setattr(os, "link", broken_link)
    with pytest.raises(Exception, match="could not publish"):
        storage.put(URI, b"data")
    assert not storage.exists(URI)
    assert list((storage.root / ".staging").iterdir()) == []
    monkeypatch.undo()
    storage.put(URI, b"data")  # a retry succeeds
    assert storage.get(URI) == b"data"


# --- hash verification ----------------------------------------------------------------------


def test_verify_detects_corruption_without_repairing(storage: LocalDocumentStorage) -> None:
    storage.put(URI, b"good content")
    good = sha256_bytes(b"good content")
    storage.verify(URI, good)
    storage.verify(URI, good.upper())  # hex case does not matter
    path = storage.resolve(URI)
    path.chmod(stat.S_IWRITE | stat.S_IREAD)  # simulate on-disk corruption outside the API
    path.write_bytes(b"bad content")
    with pytest.raises(StorageIntegrityError):
        storage.verify(URI, good)
    with pytest.raises(ImmutableObjectError):  # and a re-put of the good bytes does not "fix" it
        storage.put(URI, b"good content")
    assert storage.get(URI) == b"bad content"


# --- chunk span checks ----------------------------------------------------------------------

TEXT = "Heading\nbody one\nbody two\n"


def _row(ordinal: int, start: int, end: int, content: str | None = None) -> ChunkRow:
    piece = TEXT[start:end] if content is None else content
    return ChunkRow(ordinal, start, end, piece, sha256_text(piece))


def test_chunk_span_checks() -> None:
    good = [_row(0, 0, 7), _row(1, 8, 25)]
    assert check_chunk_spans(TEXT, good) == []
    assert "chunk_offsets" in check_chunk_spans(TEXT, [_row(0, 0, 7, "Headinx")])
    assert "chunk_offsets" in check_chunk_spans(TEXT, [_row(0, 0, 7), _row(1, 5, 25)])  # overlap
    assert "chunk_offsets" in check_chunk_spans(TEXT, [_row(0, 0, 999)])  # out of bounds
    assert "chunk_ordinals" in check_chunk_spans(TEXT, [_row(1, 0, 7)])
    assert "chunk_coverage" in check_chunk_spans(TEXT, [_row(0, 0, 7)])  # text left out
