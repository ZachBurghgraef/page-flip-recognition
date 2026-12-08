"""Scrub an Item Store, from Python or the command line (CI, a pre-finalize step).

`verify_store` re-hashes every stored Item and compares it with its name.

Usage: python -m ml_framework.verify_store STORE_ROOT [--manifest CSV]

`--manifest` names a CSV with a `file_hash` column, such as a saved Manifest.
Exits 0 when every stored Item is intact and every hash in the CSV has one, 1
otherwise. Orphans, unknown files and duplicates are printed but don't fail the
check. See `verify_store` and `StoreReport` for what is checked and changed.
"""

import argparse
import contextlib
import csv
import dataclasses
import pathlib
import sys
from collections.abc import Iterable, Sequence

from ml_framework.item_store import (
    PARTIAL_SUFFIX,
    QUARANTINE,
    SHARD_NAME,
    content_matches_name,
    name_hash,
    quarantine,
)


@dataclasses.dataclass(frozen=True)
class StoreReport:
    """What `verify_store` found, each field sorted.

    - `corrupt`: (where found, where quarantined) for each stored file whose
      content didn't match its name.
    - `stray_temps`: leftover `.partial` files, now deleted.
    - `missing`: hashes asked for with no intact stored Item.
    - `orphans`: every stored copy of a hash none asked for; reported only.
    - `unknown`: anything else in the store, such as a file not named like an
      Item or a file directly under the root; reported only.
    - `duplicates`: every copy of a hash stored under more than one name (the
      same content from `x.jpg` and `y.JPG`); reported only.

    Only `corrupt` and `missing` make the store not `ok`.
    """

    corrupt: tuple[tuple[pathlib.Path, pathlib.Path], ...]
    stray_temps: tuple[pathlib.Path, ...]
    missing: tuple[str, ...]
    orphans: tuple[pathlib.Path, ...]
    unknown: tuple[pathlib.Path, ...]
    duplicates: tuple[pathlib.Path, ...]

    @property
    def ok(self) -> bool:
        """Whether every stored Item is intact and none asked for is missing."""
        return not self.corrupt and not self.missing


def _walk(store_root: pathlib.Path) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    """Split what's under `store_root`, quarantine aside, into two sorted lists.

    First everything inside a shard folder (`<two hex digits>/`), then
    everything else directly under the root.
    """
    in_shards = []
    elsewhere = []
    for entry in sorted(store_root.iterdir()):
        if entry.name == QUARANTINE:
            continue
        if entry.is_dir() and SHARD_NAME.fullmatch(entry.name) is not None:
            in_shards.extend(sorted(entry.iterdir()))
        else:
            elsewhere.append(entry)
    return in_shards, elsewhere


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
    corrupt = []
    stray_temps = []
    in_shards, unknown = _walk(store_root)
    intact = {}
    for stored in in_shards:
        if not stored.is_file():
            unknown.append(stored)
        elif stored.name.endswith(PARTIAL_SUFFIX):
            stored.unlink()
            stray_temps.append(stored)
        elif name_hash(stored) is None:
            unknown.append(stored)
        elif content_matches_name(stored):
            intact.setdefault(name_hash(stored), []).append(stored)
        else:
            with contextlib.suppress(FileNotFoundError):  # another run moved it
                corrupt.append((stored, quarantine(stored, store_root)))
    missing = orphans = ()
    if file_hashes is not None:
        wanted = set(file_hashes)
        missing = tuple(sorted(wanted - intact.keys()))
        orphans = tuple(sorted(p for h in intact.keys() - wanted for p in intact[h]))
    return StoreReport(
        corrupt=tuple(corrupt),
        stray_temps=tuple(stray_temps),
        missing=missing,
        orphans=orphans,
        unknown=tuple(sorted(unknown)),
        duplicates=tuple(
            sorted(p for ps in intact.values() if len(ps) > 1 for p in ps)
        ),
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

    file_hashes = None if args.manifest is None else _read_file_hashes(args.manifest)
    report = verify_store(args.store_root, file_hashes)

    lines = [f"corrupt: {found} -> {moved}" for found, moved in report.corrupt]
    lines += [f"stray temp (deleted): {path}" for path in report.stray_temps]
    lines += [f"missing: {file_hash}" for file_hash in report.missing]
    lines += [f"orphan (kept): {path}" for path in report.orphans]
    lines += [f"unknown (kept): {path}" for path in report.unknown]
    lines += [f"duplicate (kept): {path}" for path in report.duplicates]
    sys.stdout.writelines(f"{line}\n" for line in lines)
    return 0 if report.ok else 1


def _read_file_hashes(manifest: pathlib.Path) -> list[str]:
    """Return the `file_hash` column of a CSV."""
    with manifest.open(newline="") as manifest_file:
        return [record["file_hash"] for record in csv.DictReader(manifest_file)]


if __name__ == "__main__":
    sys.exit(main())
