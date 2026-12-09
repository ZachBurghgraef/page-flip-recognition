"""Scrub an Item Store: re-hash every stored Item and compare it with its name.

Through `verify_store` and through `python -m ml_framework.verify_store`, which
CI or a pre-finalize step gates on.
"""

import os
import pathlib
import subprocess
import sys

import pytest

from ml_framework.item_store import store_item
from ml_framework.testing import (
    quarantine_path,
    quarantined_contents,
    snapshot_files,
    stored_path,
    tamper,
)
from ml_framework.verify_store import StoreReport, main, verify_store

# Expected values from `printf '<content>' | sha256sum`.
ITEM_ONE = "1d79a1e5b5dea3c32539506612ed38557a4a855687c8e3c31a395efc9273a738"
ITEM_TWO = "ca53c5144733169a3c67385033b74a01eb190cf78056a5390a3f11aaa750cdf2"
ITEM_THREE = "de9a322c81b5c44734c08dd734f07fa310df4abd6efadf8855ffaa5debe17aea"
# argparse's exit status for a bad command line.
USAGE_ERROR = 2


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
    """Intact Items, no hashes asked for: an empty report, and ok."""
    before = snapshot_files(store_root)

    report = verify_store(store_root)

    assert report == StoreReport(
        corrupt=(),
        stray_temps=(),
        missing=(),
        orphans=(),
        unknown=(),
        duplicates=(),
        writable=(),
        misplaced=(),
    )
    assert report.ok
    assert snapshot_files(store_root) == before


def test_a_corrupt_item_is_reported_and_quarantined(store_root: pathlib.Path) -> None:
    """An Item whose content no longer matches its name is moved to quarantine.

    The report pairs where it was found with where it went.
    """
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    tamper(stored, b"item 0ne")

    report = verify_store(store_root)

    quarantined = quarantine_path(store_root, f"{ITEM_ONE}.jpg")
    assert report.corrupt == ((stored, quarantined),)
    assert not report.ok
    assert not stored.exists()
    assert quarantined_contents(store_root) == [b"item 0ne"]
    assert quarantined.read_bytes() == b"item 0ne"
    assert verify_store(store_root).corrupt == ()


def test_a_stray_temp_file_is_reported_and_deleted(store_root: pathlib.Path) -> None:
    """A `.partial` left by an interrupted write is removed; it is not corrupt."""
    stray = stored_path(store_root, ITEM_THREE, ".jpg").with_name(
        f".{ITEM_THREE}.jpg.k3j9x2.partial"
    )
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
    assert report.orphans == (stored_path(store_root, ITEM_TWO, ".jpg"),)
    assert not report.ok
    assert snapshot_files(store_root) == before


def test_a_store_with_one_of_each_problem_reports_each_once(
    store_root: pathlib.Path,
) -> None:
    """One corrupt Item, one stray temp, one missing hash, one orphan."""
    corrupt = stored_path(store_root, ITEM_ONE, ".jpg")
    tamper(corrupt, b"item 0ne")
    stray = stored_path(store_root, ITEM_TWO, ".jpg").with_name(
        f".{ITEM_TWO}.jpg.0a1b2c.partial"
    )
    stray.write_bytes(b"item t")

    report = verify_store(store_root, [ITEM_THREE])

    assert report == StoreReport(
        corrupt=((corrupt, quarantine_path(store_root, f"{ITEM_ONE}.jpg")),),
        stray_temps=(stray,),
        missing=(ITEM_THREE,),
        orphans=(stored_path(store_root, ITEM_TWO, ".jpg"),),
        unknown=(),
        duplicates=(),
        writable=(),
        misplaced=(),
    )


def test_a_corrupt_item_that_is_asked_for_is_also_missing(
    store_root: pathlib.Path,
) -> None:
    """Once quarantined, a corrupt Item no longer answers for its hash."""
    tamper(stored_path(store_root, ITEM_ONE, ".jpg"), b"item 0ne")

    report = verify_store(store_root, [ITEM_ONE, ITEM_TWO])

    assert report.missing == (ITEM_ONE,)
    assert report.orphans == ()


def test_a_store_root_that_does_not_exist_raises(tmp_path: pathlib.Path) -> None:
    """A mistyped root is an error, not an empty, clean store."""
    with pytest.raises(FileNotFoundError, match="no-such-store"):
        verify_store(tmp_path / "no-such-store")


def test_files_that_are_not_items_are_reported_as_unknown_and_kept(
    store_root: pathlib.Path,
) -> None:
    """A file not named like an Item, in a shard or at the root, is left alone.

    It isn't an Item, so it can't be corrupt; it is reported, and doesn't fail.
    """
    in_shard = stored_path(store_root, ITEM_ONE, ".jpg").with_name(".DS_Store")
    in_shard.write_bytes(b"finder metadata")
    at_root = store_root / "notes.txt"
    at_root.write_bytes(b"a note")
    before = snapshot_files(store_root)

    report = verify_store(store_root)

    assert report.unknown == (in_shard, at_root)
    assert report.corrupt == ()
    assert report.ok
    assert snapshot_files(store_root) == before


def test_a_folder_inside_a_shard_is_unknown_and_the_scrub_goes_on(
    store_root: pathlib.Path,
) -> None:
    """A folder where an Item should be is reported, and doesn't stop the scrub.

    It sorts between two corrupt Items: both are still found and quarantined,
    so the scrub never stops part-way with only some of them moved.
    """
    first, second = (stored_path(store_root, h, ".jpg") for h in (ITEM_ONE, ITEM_TWO))
    tamper(first, b"item 0ne")
    tamper(second, b"item tw0")
    folder = first.with_name(f"{ITEM_THREE}.jpg")
    folder.mkdir()

    report = verify_store(store_root)

    assert report.corrupt == (
        (first, quarantine_path(store_root, f"{ITEM_ONE}.jpg")),
        (second, quarantine_path(store_root, f"{ITEM_TWO}.jpg")),
    )
    assert report.unknown == (folder,)
    assert folder.is_dir()


def test_an_item_stored_under_two_suffixes_reports_every_copy(
    store_root: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The same content from `x.jpg` and `y.JPG` is stored twice, under one hash.

    Both copies are reported as duplicates, and both are orphans when no hash
    asked for names them; neither fails the check.
    """
    upper_case = tmp_path / "source" / "one-again.JPG"
    upper_case.write_bytes(b"item one")
    store_item(upper_case, store_root)

    report = verify_store(store_root, [ITEM_TWO])

    copies = (
        stored_path(store_root, ITEM_ONE, ".JPG"),
        stored_path(store_root, ITEM_ONE, ".jpg"),
    )
    assert report.duplicates == copies
    assert report.orphans == copies
    assert report.ok


def test_a_writable_item_is_reported_but_passes(store_root: pathlib.Path) -> None:
    """An intact Item that isn't read-only (an older store) is named, not failed.

    `store_item` makes it read-only the next time it is stored.
    """
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    stored.chmod(0o644)

    report = verify_store(store_root)

    assert report.writable == (stored,)
    assert report.corrupt == ()
    assert report.ok


def test_an_item_in_the_wrong_shard_is_misplaced_not_intact(
    store_root: pathlib.Path,
) -> None:
    """An Item under a shard other than its hash's first two digits can't be found.

    It is reported as misplaced, left where it is, and doesn't answer for its
    hash, which is then missing.
    """
    misplaced = store_root / "ff" / f"{ITEM_ONE}.jpg"
    misplaced.parent.mkdir()
    stored_path(store_root, ITEM_ONE, ".jpg").replace(misplaced)

    report = verify_store(store_root, [ITEM_ONE, ITEM_TWO])

    assert report.misplaced == (misplaced,)
    assert report.missing == (ITEM_ONE,)
    assert report.corrupt == ()
    assert misplaced.read_bytes() == b"item one"


def test_links_in_the_store_are_unknown_never_items(
    store_root: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The store never writes links, so none is taken as an Item or a shard.

    Here a link named like an Item points at the right content, and a link
    named like a shard points at a folder holding an Item: both are unknown,
    so the hash they seem to hold is missing.
    """
    outside = tmp_path / "outside"
    (outside / "de").mkdir(parents=True)
    (outside / "three.jpg").write_bytes(b"item three")
    (outside / "de" / f"{ITEM_THREE}.jpg").write_bytes(b"item three")
    link_as_item = stored_path(store_root, ITEM_THREE, ".jpg")
    link_as_item.parent.mkdir()
    link_as_item.symlink_to(outside / "three.jpg")
    link_as_shard = store_root / "df"
    link_as_shard.symlink_to(outside / "de", target_is_directory=True)

    report = verify_store(store_root, [ITEM_ONE, ITEM_TWO, ITEM_THREE])

    assert report.unknown == (link_as_item, link_as_shard)
    assert report.missing == (ITEM_THREE,)
    assert report.corrupt == ()


def test_a_store_whose_root_is_a_link_works_like_any_other(
    tmp_path: pathlib.Path,
) -> None:
    """Moving the whole store and linking its root is the supported way to move it."""
    real = tmp_path / "other-disk" / "item-store"
    real.mkdir(parents=True)
    linked_root = tmp_path / "item-store"
    linked_root.symlink_to(real, target_is_directory=True)
    source = tmp_path / "source.jpg"
    source.write_bytes(b"item one")

    assert store_item(source, linked_root) == ITEM_ONE

    assert stored_path(real, ITEM_ONE, ".jpg").read_bytes() == b"item one"
    report = verify_store(linked_root, [ITEM_ONE])
    assert report.ok
    assert report.unknown == ()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read a mode-000 file")
def test_an_unreadable_item_is_reported_as_corrupt(store_root: pathlib.Path) -> None:
    """An Item that can't be read can't be vouched for: it is quarantined.

    The scrub carries on past it to the other Items.
    """
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    stored.chmod(0o000)

    report = verify_store(store_root, [ITEM_ONE, ITEM_TWO])

    assert report.corrupt == ((stored, quarantine_path(store_root, f"{ITEM_ONE}.jpg")),)
    assert report.missing == (ITEM_ONE,)
    assert not report.ok


# The command line


def test_a_clean_store_exits_zero(store_root: pathlib.Path) -> None:
    """Nothing wrong: exit status 0."""
    assert main([str(store_root)]) == 0


def test_a_corrupt_item_exits_non_zero_and_is_named(
    store_root: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A corrupt Item fails the check; the output names it and where it went."""
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    tamper(stored, b"item 0ne")

    assert main([str(store_root)]) != 0
    quarantined = quarantine_path(store_root, f"{ITEM_ONE}.jpg")
    assert f"corrupt: {stored} -> {quarantined}" in capsys.readouterr().out


def _write_manifest(path: pathlib.Path, file_hashes: list[str]) -> pathlib.Path:
    """Write a CSV with a `file_hash` column and one other column, by hand."""
    lines = ["original_path,file_hash"]
    lines += [
        f"item_{index}.jpg,{file_hash}" for index, file_hash in enumerate(file_hashes)
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_a_missing_item_exits_non_zero_and_is_named(
    store_root: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A Manifest hash with no stored Item fails the check."""
    manifest = _write_manifest(
        tmp_path / "manifest.csv", [ITEM_ONE, ITEM_TWO, ITEM_THREE]
    )

    assert main([str(store_root), "--manifest", str(manifest)]) != 0
    assert ITEM_THREE in capsys.readouterr().out


def test_orphans_are_reported_but_pass(
    store_root: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An orphan may belong to another Dataset Variant: reported, not a failure."""
    manifest = _write_manifest(tmp_path / "manifest.csv", [ITEM_ONE])

    assert main([str(store_root), "--manifest", str(manifest)]) == 0
    assert ITEM_TWO in capsys.readouterr().out


def _run_module(*args: str) -> subprocess.CompletedProcess[str]:
    """Run `python -m ml_framework.verify_store` with the test's own interpreter."""
    command = [sys.executable, "-m", "ml_framework.verify_store", *args]
    # Our own module and test-made paths, no shell: nothing untrusted is run.
    return subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603


def test_runs_as_a_module(store_root: pathlib.Path) -> None:
    """`python -m ml_framework.verify_store` runs `main` and exits with its status."""
    stored_path(store_root, ITEM_ONE, ".jpg").unlink()
    manifest = _write_manifest(store_root.parent / "manifest.csv", [ITEM_ONE])

    clean = _run_module(str(store_root))
    failing = _run_module(str(store_root), "--manifest", str(manifest))

    assert (clean.returncode, failing.returncode) == (0, 1)
    assert f"missing: {ITEM_ONE}" in failing.stdout


def test_unknown_files_are_printed_but_pass(
    store_root: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stray file in the store is named in the output, and the check passes."""
    (store_root / "notes.txt").write_bytes(b"a note")

    assert main([str(store_root)]) == 0
    assert f"unknown (kept): {store_root / 'notes.txt'}" in capsys.readouterr().out


def test_duplicates_are_printed_but_pass(
    store_root: pathlib.Path, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each copy of an Item stored under two names is named; the check passes."""
    upper_case = tmp_path / "source" / "one-again.JPG"
    upper_case.write_bytes(b"item one")
    store_item(upper_case, store_root)

    assert main([str(store_root)]) == 0
    out = capsys.readouterr().out
    for suffix in (".JPG", ".jpg"):
        assert f"duplicate (kept): {stored_path(store_root, ITEM_ONE, suffix)}" in out


def test_writable_items_are_printed_but_pass(
    store_root: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A writable Item is named in the output, and the check passes."""
    stored = stored_path(store_root, ITEM_ONE, ".jpg")
    stored.chmod(0o644)

    assert main([str(store_root)]) == 0
    assert f"writable (re-ingest fixes): {stored}" in capsys.readouterr().out


def test_misplaced_items_are_printed(
    store_root: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A misplaced Item is named in the output; on its own it doesn't fail."""
    misplaced = store_root / "ff" / f"{ITEM_ONE}.jpg"
    misplaced.parent.mkdir()
    stored_path(store_root, ITEM_ONE, ".jpg").replace(misplaced)

    assert main([str(store_root)]) == 0
    assert f"misplaced (kept): {misplaced}" in capsys.readouterr().out


def test_a_csv_without_file_hash_is_a_usage_error(
    store_root: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A clear message, not a traceback; still a non-zero exit."""
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("original_path,label\nitem_0.jpg,a\n")

    with pytest.raises(SystemExit) as exited:
        main([str(store_root), "--manifest", str(manifest)])

    assert exited.value.code == USAGE_ERROR
    assert f"{manifest} has no file_hash column" in capsys.readouterr().err


def test_a_missing_store_root_is_a_usage_error(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A mistyped root gets a clear message, not a traceback."""
    with pytest.raises(SystemExit) as exited:
        main([str(tmp_path / "no-such-store")])

    assert exited.value.code == USAGE_ERROR
    assert f"No Item Store at {tmp_path / 'no-such-store'}" in capsys.readouterr().err


def test_a_linked_shard_is_explained_in_the_output(
    store_root: pathlib.Path, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The line for a linked shard says what it is and what to do instead."""
    shard = stored_path(store_root, ITEM_ONE, ".jpg").parent
    elsewhere = tmp_path / "elsewhere"
    shard.replace(elsewhere)
    shard.symlink_to(elsewhere, target_is_directory=True)

    main([str(store_root)])

    assert (
        f"unknown (kept): {shard} (a link to a folder; the store must be plain "
        "folders: move the whole store and link its root instead)"
    ) in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["folder", "unreadable"])
def test_a_manifest_that_cannot_be_read_is_a_usage_error(
    store_root: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    kind: str,
) -> None:
    """A folder or an unreadable file given as the Manifest gets a clear message."""
    manifest = tmp_path / "manifest.csv"
    if kind == "folder":
        manifest.mkdir()
    else:
        if os.geteuid() == 0:
            pytest.skip("root can read a mode-000 file")
        manifest.write_text(f"file_hash\n{ITEM_ONE}\n")
        manifest.chmod(0o000)

    with pytest.raises(SystemExit) as exited:
        main([str(store_root), "--manifest", str(manifest)])

    assert exited.value.code == USAGE_ERROR
    assert f"cannot read {manifest}" in capsys.readouterr().err


def test_a_file_vanishing_during_the_scrub_is_not_a_usage_error(
    store_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the command line's own mistakes are usage errors.

    A file that vanishes mid-scrub means another writer is running, which the
    store doesn't support: the error is raised as it is, not hidden as exit 2.
    The scrub is replaced here by one that meets such a file.
    """

    def a_file_vanishes(*_args: object) -> None:
        """Fail the way the scrub would if a file vanished under it."""
        raise FileNotFoundError(2, "No such file or directory", "vanished.jpg")

    monkeypatch.setattr("ml_framework.verify_store.verify_store", a_file_vanishes)

    with pytest.raises(FileNotFoundError, match=r"vanished\.jpg"):
        main([str(store_root)])


def test_blank_and_padded_file_hash_cells_are_read_as_their_hashes(
    store_root: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Spaces around a hash are dropped and an empty cell names nothing.

    So the only finding is the one real missing hash, and nothing is an orphan.
    """
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "original_path,file_hash\n"
        f"one.jpg, {ITEM_ONE} \n"
        "blank.jpg,\n"
        f"two.jpg,{ITEM_TWO}\n"
        f"three.jpg,{ITEM_THREE}\n"
    )

    assert main([str(store_root), "--manifest", str(manifest)]) == 1
    assert capsys.readouterr().out == f"missing: {ITEM_THREE}\n"
