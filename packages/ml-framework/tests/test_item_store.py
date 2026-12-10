"""Keep each Item once in an Item Store, under the sha256 of its content."""

import os
import pathlib
import stat

import pytest

from ml_framework.item_store import (
    MissingItemError,
    ShardNotAFolderError,
    find_item,
    quarantine,
    store_item,
)
from ml_framework.testing import (
    quarantine_path,
    quarantined_contents,
    snapshot_files,
    stored_path,
    tamper,
)

# Expected values from `printf '<content>' | sha256sum`.
ITEM_ONE = "1d79a1e5b5dea3c32539506612ed38557a4a855687c8e3c31a395efc9273a738"
ITEM_TWO = "ca53c5144733169a3c67385033b74a01eb190cf78056a5390a3f11aaa750cdf2"
# r--r--r--
READ_ONLY_FOR_ALL = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH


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

    contents = sorted(content for content, _ in snapshot_files(store_root).values())
    assert contents == [b"item one", b"item two"]


def test_storing_again_adds_and_rewrites_nothing(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """A second store of the same content leaves the store byte- and mtime-equal."""
    store_item(source / "a.jpg", store_root)
    before = snapshot_files(store_root)

    store_item(source / "a.jpg", store_root)
    store_item(source / "c.jpg", store_root)

    assert snapshot_files(store_root) == before


def test_stored_items_are_read_only(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """A stored Item is r--r--r--, so nothing edits it in place by accident."""
    store_item(source / "a.jpg", store_root)

    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    assert stat.S_IMODE(stored.stat().st_mode) == READ_ONLY_FOR_ALL


def test_storing_again_makes_an_intact_writable_item_read_only(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """An Item stored before Items were read-only is fixed in place, not rewritten."""
    store_item(source / "a.jpg", store_root)
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    stored.chmod(0o644)
    before = snapshot_files(store_root)

    store_item(source / "a.jpg", store_root)

    assert stat.S_IMODE(stored.stat().st_mode) == READ_ONLY_FOR_ALL
    assert snapshot_files(store_root) == before


def test_an_overwritten_item_is_quarantined_and_repaired(
    source: pathlib.Path, store_root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Storing again re-checks the stored copy; a bad one is moved aside, rewritten."""
    store_item(source / "a.jpg", store_root)
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    tamper(stored, b"item 0ne")

    assert store_item(source / "a.jpg", store_root) == ITEM_ONE

    assert stored.read_bytes() == b"item one"
    assert stat.S_IMODE(stored.stat().st_mode) == READ_ONLY_FOR_ALL
    assert quarantined_contents(store_root) == [b"item 0ne"]
    assert str(quarantine_path(store_root, f"{ITEM_ONE}.jpg")) in caplog.text


def test_a_truncated_item_is_quarantined_and_repaired(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """A stored Item cut short is caught the same way as one overwritten."""
    store_item(source / "a.jpg", store_root)
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    tamper(stored, b"item")

    store_item(source / "a.jpg", store_root)

    assert stored.read_bytes() == b"item one"
    assert quarantined_contents(store_root) == [b"item"]


def test_a_folder_where_an_item_belongs_is_quarantined_and_replaced(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """Anything at an Item's path that isn't a regular file is damage, not a crash."""
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    stored.mkdir(parents=True)
    (stored / "inside.txt").write_bytes(b"kept")

    assert store_item(source / "a.jpg", store_root) == ITEM_ONE

    assert stored.read_bytes() == b"item one"
    moved = quarantine_path(store_root, f"{ITEM_ONE}.jpg")
    assert (moved / "inside.txt").read_bytes() == b"kept"


@pytest.mark.parametrize("link", ["live", "dangling"])
def test_a_link_where_an_item_belongs_is_quarantined_and_replaced(
    source: pathlib.Path, store_root: pathlib.Path, link: str
) -> None:
    """The store never writes links, so one at an Item's path is replaced.

    Even a link to the right content: the Item must be a file the store owns.
    """
    elsewhere = store_root.parent / "elsewhere.jpg"
    if link == "live":
        elsewhere.write_bytes(b"item one")
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    stored.parent.mkdir(parents=True)
    stored.symlink_to(elsewhere)

    store_item(source / "a.jpg", store_root)

    assert not stored.is_symlink()
    assert stored.read_bytes() == b"item one"
    assert quarantine_path(store_root, f"{ITEM_ONE}.jpg").is_symlink()


@pytest.mark.parametrize("kind", ["file", "folder"])
def test_a_quarantine_that_cannot_move_its_entry_claims_no_name(
    store_root: pathlib.Path, kind: str
) -> None:
    """If the move fails (here, a read-only shard), no claimed name is left over."""
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    stored.parent.mkdir(parents=True)
    if kind == "file":
        stored.write_bytes(b"item 0ne")
    else:
        stored.mkdir()
    stored.parent.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            quarantine(stored, store_root)
    finally:
        stored.parent.chmod(0o755)

    assert list(quarantine_path(store_root, "").iterdir()) == []


@pytest.mark.parametrize("kind", ["link", "file"])
def test_a_shard_that_is_not_a_plain_folder_is_refused_and_left_alone(
    source: pathlib.Path, store_root: pathlib.Path, kind: str
) -> None:
    """A shard must be a plain folder: a link or a file there stops the store.

    Nothing is moved or deleted; the error says what to do instead.
    """
    shard = stored_path(store_root, ITEM_ONE, ".jpg").parent
    store_root.mkdir()
    elsewhere = store_root.parent / "elsewhere"
    elsewhere.mkdir()
    if kind == "link":
        shard.symlink_to(elsewhere, target_is_directory=True)
        expected = "a link to a folder"
    else:
        shard.write_bytes(b"not a folder")
        expected = "a file"

    with pytest.raises(ShardNotAFolderError) as refused:
        store_item(source / "a.jpg", store_root)

    message = str(refused.value)
    assert f"{shard} is {expected}, not a folder" in message
    assert "move the whole store and link its root instead" in message
    if kind == "link":
        assert shard.is_symlink()
        assert list(elsewhere.iterdir()) == []
    else:
        assert shard.read_bytes() == b"not a folder"
    assert not quarantine_path(store_root, "").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read a mode-000 file")
def test_an_unreadable_item_is_quarantined_and_repaired(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """A stored copy that can't be read can't be checked, so it is replaced."""
    store_item(source / "a.jpg", store_root)
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    stored.chmod(0o000)

    assert store_item(source / "a.jpg", store_root) == ITEM_ONE

    assert stored.read_bytes() == b"item one"
    assert quarantine_path(store_root, f"{ITEM_ONE}.jpg").exists()


def test_quarantine_keeps_every_bad_copy(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """An Item that goes bad twice leaves both bad copies in quarantine."""
    store_item(source / "a.jpg", store_root)
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    tamper(stored, b"first bad copy")
    store_item(source / "a.jpg", store_root)
    tamper(stored, b"second bad copy")
    store_item(source / "a.jpg", store_root)

    assert quarantined_contents(store_root) == [b"first bad copy", b"second bad copy"]


def test_quarantine_never_replaces_a_name_already_taken(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """Claiming a quarantine name and taking it is one step, so nothing is lost.

    A dangling link holds the first name: it doesn't `exists()`, but the name is
    taken all the same, so the bad copy gets the next name and the link stays.
    """
    store_item(source / "a.jpg", store_root)
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    tamper(stored, b"item 0ne")
    taken = quarantine_path(store_root, f"{ITEM_ONE}.jpg")
    taken.parent.mkdir()
    taken.symlink_to(store_root / "nowhere")

    moved = quarantine(stored, store_root)

    assert moved == quarantine_path(store_root, f"{ITEM_ONE}.jpg.1")
    assert moved.read_bytes() == b"item 0ne"
    assert taken.is_symlink()


def test_quarantining_a_file_that_is_gone_raises_and_claims_no_name(
    store_root: pathlib.Path,
) -> None:
    """Quarantining a file that is not there fails, and leaves no claimed name."""
    gone = stored_path(store_root, ITEM_ONE, ".jpg")
    gone.parent.mkdir(parents=True)

    with pytest.raises(FileNotFoundError):
        quarantine(gone, store_root)

    assert snapshot_files(store_root) == {}


def test_storing_never_changes_the_source(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """The source file is read, never written."""
    before = snapshot_files(source)

    store_item(source / "a.jpg", store_root)

    assert snapshot_files(source) == before


def test_a_failed_write_leaves_no_item_and_no_temp_file(
    source: pathlib.Path, store_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the disk fails mid-write, nothing half-written is left in the store."""

    def failing_fsync(_fd: int) -> None:
        raise OSError(5, "simulated I/O error")

    monkeypatch.setattr("os.fsync", failing_fsync)

    with pytest.raises(OSError, match="simulated I/O error"):
        store_item(source / "a.jpg", store_root)

    assert snapshot_files(store_root) == {}


def test_find_item_returns_the_stored_copy_whatever_its_suffix(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """A Manifest records no suffix, so `.jpg` and none are both found."""
    store_item(source / "a.jpg", store_root)
    (source / "d").write_bytes(b"item two")
    store_item(source / "d", store_root)

    assert find_item(store_root, ITEM_ONE) == stored_path(store_root, ITEM_ONE, ".jpg")
    assert find_item(store_root, ITEM_TWO) == stored_path(store_root, ITEM_TWO, "")


def test_find_item_raises_for_a_hash_not_stored(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """Neither an unstored hash nor a missing store yields a path."""
    store_item(source / "a.jpg", store_root)

    with pytest.raises(MissingItemError, match=ITEM_TWO):
        find_item(store_root, ITEM_TWO)
    with pytest.raises(MissingItemError):
        find_item(store_root / "absent", ITEM_ONE)
