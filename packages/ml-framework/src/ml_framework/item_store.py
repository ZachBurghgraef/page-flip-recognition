"""Keep each Item once, under the sha256 of its content (ADR 0001, ADR 0005).

An Item Store lives at a root the Project chooses; there is no default. Each
Item is stored read-only at `<root>/<hash[:2]>/<hash><suffix>`, written durably,
and rewritten only to repair it: a stored file whose content no longer matches
its name is moved to `<root>/quarantine/` and written afresh from the source.
See docs/research/item-store-integrity.md.
"""

import dataclasses
import hashlib
import logging
import os
import pathlib
import tempfile
from collections.abc import Iterable

logger = logging.getLogger(__name__)

QUARANTINE = "quarantine"
PARTIAL_SUFFIX = ".partial"

# r--r--r--: an Item is never edited in place (mkstemp creates files as 0600).
STORED_ITEM_MODE = 0o444


def _write_durably(target: pathlib.Path, data: bytes) -> None:
    """Write `data` to `target` so that `target` is never seen half-written.

    The bytes go to a uniquely named temp file in the same folder, are fsynced,
    then renamed over `target`; the folder is fsynced so the rename survives a
    crash. See docs/research/item-store-integrity.md, section 6.2.
    """
    fd, partial_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=PARTIAL_SUFFIX
    )
    partial = pathlib.Path(partial_name)
    try:
        with os.fdopen(fd, "wb") as partial_file:
            partial_file.write(data)
            partial_file.flush()
            os.fsync(partial_file.fileno())
        partial.chmod(STORED_ITEM_MODE)
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    folder_fd = os.open(target.parent, os.O_RDONLY)
    try:
        os.fsync(folder_fd)
    finally:
        os.close(folder_fd)


def _quarantine(stored: pathlib.Path, store_root: pathlib.Path) -> pathlib.Path:
    """Move a bad stored file to `<store_root>/quarantine/` and return its new path.

    Nothing already in quarantine is overwritten: a repeat gets a numbered name.
    """
    folder = store_root / QUARANTINE
    folder.mkdir(exist_ok=True)
    destination = folder / stored.name
    attempt = 0
    while destination.exists():
        attempt += 1
        destination = folder / f"{stored.name}.{attempt}"
    stored.replace(destination)
    return destination


def _name_hash(stored: pathlib.Path) -> str:
    """Return the hash a stored file is named by: its name without the suffix."""
    return stored.name.split(".")[0]


def _content_matches_name(stored: pathlib.Path) -> bool:
    """Return whether the file's sha256 is its name without the suffix."""
    return hashlib.sha256(stored.read_bytes()).hexdigest() == _name_hash(stored)


def store_item(path: pathlib.Path, store_root: pathlib.Path) -> str:
    """Copy one Item into the store unless an intact copy is already there.

    The bytes stored are the bytes hashed, read once. A stored copy that is
    already there is re-hashed; if it no longer matches its name it is
    quarantined, a warning names where it went, and it is written afresh from
    `path`. Return the sha256 of `path`'s content.
    """
    data = path.read_bytes()
    file_hash = hashlib.sha256(data).hexdigest()
    target = store_root / file_hash[:2] / f"{file_hash}{path.suffix}"
    if target.exists():
        if _content_matches_name(target):
            return file_hash
        quarantined = _quarantine(target, store_root)
        logger.warning(
            "Stored Item %s did not match its hash; moved it to %s and rewrote it "
            "from %s",
            target,
            quarantined,
            path,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    _write_durably(target, data)
    return file_hash


@dataclasses.dataclass(frozen=True)
class StoreReport:
    """What `verify_store` found, each field sorted.

    `corrupt`: stored files whose content didn't match their name, now
    quarantined (as found, under the store root). `stray_temps`: leftover
    `.partial` files, now deleted. `missing`: hashes asked for with no intact
    stored Item. `orphans`: stored Items no hash asked for; reported only.
    """

    corrupt: tuple[pathlib.Path, ...]
    stray_temps: tuple[pathlib.Path, ...]
    missing: tuple[str, ...]
    orphans: tuple[pathlib.Path, ...]

    @property
    def ok(self) -> bool:
        """Whether every stored Item is intact and none asked for is missing."""
        return not self.corrupt and not self.missing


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
    intact = {}
    for stored in sorted(store_root.glob("*/*")):
        if stored.parent.name == QUARANTINE:
            continue
        if stored.name.endswith(PARTIAL_SUFFIX):
            stored.unlink()
            stray_temps.append(stored)
        elif _content_matches_name(stored):
            intact[_name_hash(stored)] = stored
        else:
            _quarantine(stored, store_root)
            corrupt.append(stored)
    missing = orphans = ()
    if file_hashes is not None:
        wanted = set(file_hashes)
        missing = tuple(sorted(wanted - intact.keys()))
        orphans = tuple(sorted(intact[h] for h in intact.keys() - wanted))
    return StoreReport(
        corrupt=tuple(corrupt),
        stray_temps=tuple(stray_temps),
        missing=missing,
        orphans=orphans,
    )
