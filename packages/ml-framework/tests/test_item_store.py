"""Keep each Item once in an Item Store, under the sha256 of its content."""

import pathlib
import stat

import pytest

from ml_framework.item_store import quarantine, store_item
from ml_framework.testing import snapshot_files, stored_path, tamper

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
    quarantined = snapshot_files(store_root / "quarantine")
    assert [content for content, _ in quarantined.values()] == [b"item 0ne"]
    (quarantined_name,) = quarantined
    assert str(store_root / "quarantine" / quarantined_name) in caplog.text


def test_a_truncated_item_is_quarantined_and_repaired(
    source: pathlib.Path, store_root: pathlib.Path
) -> None:
    """A stored Item cut short is caught the same way as one overwritten."""
    store_item(source / "a.jpg", store_root)
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    tamper(stored, b"item")

    store_item(source / "a.jpg", store_root)

    assert stored.read_bytes() == b"item one"
    quarantined = snapshot_files(store_root / "quarantine")
    assert [content for content, _ in quarantined.values()] == [b"item"]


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

    quarantined = snapshot_files(store_root / "quarantine")
    contents = sorted(content for content, _ in quarantined.values())
    assert contents == [b"first bad copy", b"second bad copy"]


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
    (store_root / "quarantine").mkdir()
    taken = store_root / "quarantine" / f"{ITEM_ONE}.jpg"
    taken.symlink_to(store_root / "nowhere")

    moved = quarantine(stored, store_root)

    assert moved == store_root / "quarantine" / f"{ITEM_ONE}.jpg.1"
    assert moved.read_bytes() == b"item 0ne"
    assert taken.is_symlink()


def test_quarantining_a_file_that_is_gone_raises_and_claims_no_name(
    store_root: pathlib.Path,
) -> None:
    """If another process moved the bad copy first, nothing is left behind."""
    gone = stored_path(store_root, ITEM_ONE, ".jpg")
    gone.parent.mkdir(parents=True)

    with pytest.raises(FileNotFoundError):
        quarantine(gone, store_root)

    assert snapshot_files(store_root) == {}


def test_a_bad_copy_moved_away_by_another_writer_is_still_repaired(
    source: pathlib.Path, store_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process quarantining the bad copy first doesn't stop the repair.

    The other process is simulated: it takes the bad copy just before this one
    tries to.
    """
    store_item(source / "a.jpg", store_root)
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    tamper(stored, b"item 0ne")
    elsewhere = store_root.parent / "other-writer.jpg"

    def other_writer_got_there_first(
        bad: pathlib.Path, _store_root: pathlib.Path
    ) -> pathlib.Path:
        bad.replace(elsewhere)
        raise FileNotFoundError(bad)

    monkeypatch.setattr(
        "ml_framework.item_store.quarantine", other_writer_got_there_first
    )

    assert store_item(source / "a.jpg", store_root) == ITEM_ONE
    assert stored.read_bytes() == b"item one"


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
