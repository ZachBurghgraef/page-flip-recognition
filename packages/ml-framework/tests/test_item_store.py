"""Keep each Item once in an Item Store, under the sha256 of its content."""

import pathlib

import pytest

from ml_framework.item_store import store_item

# Expected values from `printf '<content>' | sha256sum`.
ITEM_ONE = "1d79a1e5b5dea3c32539506612ed38557a4a855687c8e3c31a395efc9273a738"
ITEM_TWO = "ca53c5144733169a3c67385033b74a01eb190cf78056a5390a3f11aaa750cdf2"


@pytest.fixture
def source(tmp_path: pathlib.Path) -> pathlib.Path:
    """Write three source files, two of them with identical content."""
    folder = tmp_path / "source"
    folder.mkdir()
    (folder / "a.jpg").write_bytes(b"item one")
    (folder / "b.jpg").write_bytes(b"item two")
    (folder / "c.jpg").write_bytes(b"item one")
    return folder


@pytest.fixture
def store_root(tmp_path: pathlib.Path) -> pathlib.Path:
    """Return the root of an empty Item Store."""
    return tmp_path / "item-store"


def _stored(store_root: pathlib.Path) -> dict[pathlib.Path, tuple[bytes, int]]:
    """Every file in the store with its content and modification time."""
    return {
        p.relative_to(store_root): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in store_root.rglob("*")
        if p.is_file()
    }


def test_store_item_returns_the_sha256_of_the_content(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """The hash is the content's sha256, whatever the file is called."""
    assert store_item(source / "a.jpg", store_root) == ITEM_ONE
    assert store_item(source / "b.jpg", store_root) == ITEM_TWO
    assert store_item(source / "c.jpg", store_root) == ITEM_ONE


def test_identical_content_is_stored_once(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """Three files, two alike: two stored files, holding the two contents."""
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        store_item(source / name, store_root)

    contents = sorted(content for content, _ in _stored(store_root).values())
    assert contents == [b"item one", b"item two"]


def test_storing_again_adds_and_rewrites_nothing(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """A second store of the same content leaves the store byte- and mtime-equal."""
    store_item(source / "a.jpg", store_root)
    before = _stored(store_root)

    store_item(source / "a.jpg", store_root)
    store_item(source / "c.jpg", store_root)

    assert _stored(store_root) == before


def test_storing_never_changes_the_source(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """The source file is read, never written."""
    before = _stored(source)

    store_item(source / "a.jpg", store_root)

    assert _stored(source) == before


def test_a_failed_write_leaves_no_item_and_no_temp_file(
    source: pathlib.Path, store_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the disk fails mid-write, nothing half-written is left in the store."""

    def failing_fsync(_fd: int) -> None:
        raise OSError(5, "simulated I/O error")

    monkeypatch.setattr("os.fsync", failing_fsync)

    with pytest.raises(OSError, match="simulated I/O error"):
        store_item(source / "a.jpg", store_root)

    assert _stored(store_root) == {}
