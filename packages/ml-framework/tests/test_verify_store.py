"""Scrub an Item Store: re-hash every stored Item and compare it with its name."""

import pathlib

import pytest

from ml_framework.item_store import store_item
from ml_framework.testing import snapshot_files
from ml_framework.verify_store import StoreReport, verify_store

# Expected values from `printf '<content>' | sha256sum`.
ITEM_ONE = "1d79a1e5b5dea3c32539506612ed38557a4a855687c8e3c31a395efc9273a738"
ITEM_TWO = "ca53c5144733169a3c67385033b74a01eb190cf78056a5390a3f11aaa750cdf2"
ITEM_THREE = "de9a322c81b5c44734c08dd734f07fa310df4abd6efadf8855ffaa5debe17aea"


@pytest.fixture
def store_root(tmp_path: pathlib.Path) -> pathlib.Path:
    """Return the root of an Item Store holding two intact Items."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "one.jpg").write_bytes(b"item one")
    (source / "two.jpg").write_bytes(b"item two")
    root = tmp_path / "item-store"
    store_item(source / "one.jpg", root)
    store_item(source / "two.jpg", root)
    return root


def test_a_clean_store_reports_nothing(store_root: pathlib.Path) -> None:
    """Intact Items, no Records to check against: an empty report, and ok."""
    before = snapshot_files(store_root)

    report = verify_store(store_root)

    assert report == StoreReport(corrupt=(), stray_temps=(), missing=(), orphans=())
    assert report.ok
    assert snapshot_files(store_root) == before


def _tamper(stored: pathlib.Path, content: bytes) -> None:
    """Overwrite a stored Item in place, as an accidental edit or bit rot would."""
    stored.chmod(0o600)
    stored.write_bytes(content)


def test_a_corrupt_item_is_reported_and_quarantined(store_root: pathlib.Path) -> None:
    """An Item whose content no longer matches its name is moved to quarantine."""
    stored = store_root / ITEM_ONE[:2] / f"{ITEM_ONE}.jpg"
    _tamper(stored, b"item 0ne")

    report = verify_store(store_root)

    assert report.corrupt == (stored,)
    assert not report.ok
    assert not stored.exists()
    quarantined = snapshot_files(store_root / "quarantine")
    assert [content for content, _ in quarantined.values()] == [b"item 0ne"]
    assert verify_store(store_root).corrupt == ()


def test_a_stray_temp_file_is_reported_and_deleted(store_root: pathlib.Path) -> None:
    """A `.partial` left by an interrupted write is removed; it is not corrupt."""
    stray = store_root / ITEM_THREE[:2] / f".{ITEM_THREE}.jpg.k3j9x2.partial"
    stray.parent.mkdir(exist_ok=True)
    stray.write_bytes(b"item th")

    report = verify_store(store_root)

    assert report.stray_temps == (stray,)
    assert report.corrupt == ()
    assert report.ok
    assert not stray.exists()


def test_hashes_asked_for_are_checked_for_missing_and_orphan_items(
    store_root: pathlib.Path,
) -> None:
    """A hash with no stored Item is missing; a stored Item no hash names is an orphan.

    Orphans may belong to another Dataset Variant, so they are only reported.
    """
    before = snapshot_files(store_root)

    report = verify_store(store_root, [ITEM_ONE, ITEM_THREE])

    assert report.missing == (ITEM_THREE,)
    assert report.orphans == (store_root / ITEM_TWO[:2] / f"{ITEM_TWO}.jpg",)
    assert not report.ok
    assert snapshot_files(store_root) == before


def test_a_store_with_one_of_each_problem_reports_each_once(
    store_root: pathlib.Path,
) -> None:
    """One corrupt Item, one stray temp, one missing hash, one orphan."""
    corrupt = store_root / ITEM_ONE[:2] / f"{ITEM_ONE}.jpg"
    _tamper(corrupt, b"item 0ne")
    stray = store_root / ITEM_TWO[:2] / f".{ITEM_TWO}.jpg.0a1b2c.partial"
    stray.write_bytes(b"item t")

    report = verify_store(store_root, [ITEM_THREE])

    assert report == StoreReport(
        corrupt=(corrupt,),
        stray_temps=(stray,),
        missing=(ITEM_THREE,),
        orphans=(store_root / ITEM_TWO[:2] / f"{ITEM_TWO}.jpg",),
    )


def test_a_corrupt_item_that_is_asked_for_is_also_missing(
    store_root: pathlib.Path,
) -> None:
    """Once quarantined, a corrupt Item no longer answers for its hash."""
    _tamper(store_root / ITEM_ONE[:2] / f"{ITEM_ONE}.jpg", b"item 0ne")

    report = verify_store(store_root, [ITEM_ONE, ITEM_TWO])

    assert report.missing == (ITEM_ONE,)
    assert report.orphans == ()


def test_a_store_root_that_does_not_exist_raises(tmp_path: pathlib.Path) -> None:
    """A mistyped root is an error, not an empty, clean store."""
    with pytest.raises(FileNotFoundError, match="no-such-store"):
        verify_store(tmp_path / "no-such-store")
