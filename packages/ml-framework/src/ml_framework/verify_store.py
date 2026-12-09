"""Scrub an Item Store, from Python or the command line (CI, a pre-finalize step).

`verify_store` re-hashes every stored Item and compares it with its name.

Usage: python -m ml_framework.verify_store STORE_ROOT [--manifest CSV]

`--manifest` names a CSV with a `file_hash` column, such as a saved Manifest.
Exits 0 when every stored Item is intact and every hash in the CSV has one, 1
otherwise, and 2 on a bad command line (no such store, no file_hash column).
Orphans, unknown, duplicate, writable and misplaced files are printed but don't
fail the check. See `verify_store` and `StoreReport` for what is checked and
changed.
"""

import argparse
import csv
import dataclasses
import pathlib
import stat
import sys
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

from ml_framework.item_store import (
    PARTIAL_SUFFIX,
    entry_kind,
    holds_hash,
    iter_store,
    name_hash,
    quarantine,
)

# -w--w--w-: any of these bits means a stored Item could be edited in place.
ANY_WRITE = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH


class Quarantined(NamedTuple):
    """A corrupt stored file: where it was found and where it was moved to."""

    found: pathlib.Path
    moved: pathlib.Path


@dataclasses.dataclass(frozen=True)
class StoreReport:
    """What `verify_store` found, each field sorted.

    - `corrupt`: each stored file whose content didn't match its name, or that
      couldn't be read, with where it was found and where it was quarantined.
    - `stray_temps`: leftover `.partial` files, now deleted.
    - `missing`: hashes asked for with no intact stored Item.
    - `orphans`: every stored copy of a hash none asked for; reported only.
    - `unknown`: anything else in the store, such as a file not named like an
      Item, a link, or a file directly under the root; reported only.
    - `duplicates`: every copy of a hash stored under more than one name (the
      same content from `x.jpg` and `y.JPG`); reported only.
    - `writable`: intact Items anyone may write to, as in a store written before
      Items were read-only; reported only, and made read-only by `store_item`
      the next time each is stored.
    - `misplaced`: files named like an Item but in another hash's shard, where
      nothing looks for them; not hashed, kept, and not counted as stored.

    Only `corrupt` and `missing` make the store not `ok`.
    """

    corrupt: tuple[Quarantined, ...]
    stray_temps: tuple[pathlib.Path, ...]
    missing: tuple[str, ...]
    orphans: tuple[pathlib.Path, ...]
    unknown: tuple[pathlib.Path, ...]
    duplicates: tuple[pathlib.Path, ...]
    writable: tuple[pathlib.Path, ...]
    misplaced: tuple[pathlib.Path, ...]

    @property
    def ok(self) -> bool:
        """Whether every stored Item is intact and none asked for is missing."""
        return not self.corrupt and not self.missing


@dataclasses.dataclass
class _Scrub:
    """What one pass over the store found, before comparing it with any hashes."""

    corrupt: list[Quarantined] = dataclasses.field(default_factory=list)
    stray_temps: list[pathlib.Path] = dataclasses.field(default_factory=list)
    unknown: list[pathlib.Path] = dataclasses.field(default_factory=list)
    misplaced: list[pathlib.Path] = dataclasses.field(default_factory=list)
    intact_copies_by_hash: dict[str, list[pathlib.Path]] = dataclasses.field(
        default_factory=dict
    )


def verify_store(
    store_root: pathlib.Path, file_hashes: Iterable[str] | None = None
) -> StoreReport:
    """Re-hash every stored Item and report what is wrong with the store.

    Corrupt Items are moved to `<store_root>/quarantine/`, which is not checked.
    Leftover `.partial` temp files are deleted, so don't run this while an
    ingest is writing to the same store. Given `file_hashes` (for example the
    `file_hash` column of one or more Manifests), also report the hashes with no
    intact stored Item, and the stored Items none of them names.

    Raise `FileNotFoundError` if `store_root` is not a folder.
    """
    if not store_root.is_dir():
        msg = f"No Item Store at {store_root}"
        raise FileNotFoundError(msg)
    scrub = _scrub(store_root)
    intact = scrub.intact_copies_by_hash
    missing, orphans = _compare(intact, file_hashes)
    every_intact_copy = [copy for copies in intact.values() for copy in copies]
    return StoreReport(
        corrupt=tuple(sorted(scrub.corrupt)),
        stray_temps=tuple(sorted(scrub.stray_temps)),
        missing=missing,
        orphans=orphans,
        unknown=tuple(sorted(scrub.unknown)),
        duplicates=tuple(
            sorted(
                copy for copies in intact.values() if len(copies) > 1 for copy in copies
            )
        ),
        writable=tuple(
            sorted(c for c in every_intact_copy if c.stat().st_mode & ANY_WRITE)
        ),
        misplaced=tuple(sorted(scrub.misplaced)),
    )


def _scrub(store_root: pathlib.Path) -> _Scrub:
    """Sort every entry in the store, quarantining corrupt Items and deleting temps."""
    scrub = _Scrub()
    for stored, shard in iter_store(store_root):
        file_hash = name_hash(stored)
        if shard is None:
            scrub.unknown.append(stored)
        elif stored.name.endswith(PARTIAL_SUFFIX):
            stored.unlink()
            scrub.stray_temps.append(stored)
        elif file_hash is None:
            scrub.unknown.append(stored)
        elif file_hash[:2] != shard:
            scrub.misplaced.append(stored)
        elif holds_hash(stored, file_hash):
            scrub.intact_copies_by_hash.setdefault(file_hash, []).append(stored)
        else:
            scrub.corrupt.append(Quarantined(stored, quarantine(stored, store_root)))
    return scrub


def _compare(
    intact_copies_by_hash: dict[str, list[pathlib.Path]],
    file_hashes: Iterable[str] | None,
) -> tuple[tuple[str, ...], tuple[pathlib.Path, ...]]:
    """Return the hashes asked for with no intact copy, and the copies none names.

    With no hashes asked for, both are empty.
    """
    if file_hashes is None:
        return (), ()
    wanted = set(file_hashes)
    missing = tuple(sorted(wanted - intact_copies_by_hash.keys()))
    orphans = tuple(
        sorted(
            copy
            for file_hash in intact_copies_by_hash.keys() - wanted
            for copy in intact_copies_by_hash[file_hash]
        )
    )
    return missing, orphans


def _describe_unknown(path: pathlib.Path) -> str:
    """Name an unknown entry and say what it is; for a link, what to do instead."""
    kind = entry_kind(path)
    if path.is_symlink():
        return (
            f"{path} ({kind}; the store must be plain folders: move the whole "
            "store and link its root instead)"
        )
    return f"{path} ({kind})"


# One output line per finding: the report field, its label, and how to show it.
_OUTPUT: tuple[tuple[str, str, Callable[[Any], str]], ...] = (
    ("corrupt", "corrupt", lambda q: f"{q.found} -> {q.moved}"),
    ("stray_temps", "stray temp (deleted)", str),
    ("missing", "missing", str),
    ("orphans", "orphan (kept)", str),
    ("unknown", "unknown (kept)", _describe_unknown),
    ("duplicates", "duplicate (kept)", str),
    ("writable", "writable (re-ingest fixes)", str),
    ("misplaced", "misplaced (kept)", str),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Verify the Item Store named in `argv`, print the report, return the status."""
    parser = argparse.ArgumentParser(
        prog="python -m ml_framework.verify_store",
        description="Re-hash every stored Item and report what is wrong.",
    )
    parser.add_argument("store_root", type=pathlib.Path, help="the Item Store's root")
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        help="a CSV with a file_hash column; check for missing and orphan Items",
    )
    args = parser.parse_args(argv)

    # Only the command line's own mistakes are usage errors; anything that goes
    # wrong during the scrub itself is raised as it is.
    if not args.store_root.is_dir():
        parser.error(f"No Item Store at {args.store_root}")
    file_hashes = None
    if args.manifest is not None:
        try:
            file_hashes = _read_file_hashes(args.manifest)
        except ValueError as error:
            parser.error(str(error))
        except OSError as error:
            parser.error(f"cannot read {args.manifest}: {error.strerror or error}")
    report = verify_store(args.store_root, file_hashes)

    sys.stdout.writelines(
        f"{label}: {show(finding)}\n"
        for field, label, show in _OUTPUT
        for finding in getattr(report, field)
    )
    return 0 if report.ok else 1


def _read_file_hashes(manifest: pathlib.Path) -> list[str]:
    """Return the non-blank `file_hash` values of a CSV, stripped of spaces.

    Raise `ValueError` if the CSV has no `file_hash` column.
    """
    with manifest.open(newline="") as manifest_file:
        records = csv.DictReader(manifest_file)
        if "file_hash" not in (records.fieldnames or ()):
            msg = f"{manifest} has no file_hash column"
            raise ValueError(msg)
        hashes = ((record["file_hash"] or "").strip() for record in records)
        return [file_hash for file_hash in hashes if file_hash]


if __name__ == "__main__":
    sys.exit(main())
