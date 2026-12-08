"""Check an Item Store from the command line, for CI or a pre-finalize step.

Usage: python -m ml_framework.verify_store STORE_ROOT [--manifest CSV]

`--manifest` names a CSV with a `file_hash` column, such as a saved Manifest.
Exits 0 when every stored Item is intact and every hash in the CSV has one, 1
otherwise; orphans are printed but don't fail the check. See `verify_store` in
`ml_framework.item_store` for what is checked and what is changed.
"""

import argparse
import csv
import pathlib
import sys
from collections.abc import Sequence

from ml_framework.item_store import verify_store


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

    lines = [f"corrupt (quarantined): {path}" for path in report.corrupt]
    lines += [f"stray temp (deleted): {path}" for path in report.stray_temps]
    lines += [f"missing: {file_hash}" for file_hash in report.missing]
    lines += [f"orphan (kept): {path}" for path in report.orphans]
    sys.stdout.writelines(f"{line}\n" for line in lines)
    return 0 if report.ok else 1


def _read_file_hashes(manifest: pathlib.Path) -> list[str]:
    """Return the `file_hash` column of a CSV."""
    with manifest.open(newline="") as manifest_file:
        return [record["file_hash"] for record in csv.DictReader(manifest_file)]


if __name__ == "__main__":
    sys.exit(main())
