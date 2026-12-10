"""Keep each Item once, under the sha256 of its content (ADR 0001, ADR 0005).

An Item Store lives at a root the Project chooses; there is no default. Each
Item is stored read-only at `<root>/<hash[:2]>/<hash><suffix>`, written durably,
and rewritten only to repair it: a stored file whose content no longer matches
its name is moved to `<root>/quarantine/` and written afresh from the source.
See docs/research/item-store-integrity.md.

The store must be plain folders: no shard folder may be a link or a file. To
move a store (to another disk, say), move the whole store and link its root;
`store_item` refuses a shard that isn't a plain folder rather than writing
through it.

One writer at a time is assumed: run one ingest, or one `verify_store`, per
store at once. Overlapping runs are not supported; for one, a `verify_store`
deletes any `.partial` an ingest is still writing.
"""

import hashlib
import logging
import os
import pathlib
import re
import stat
import tempfile
from collections.abc import Iterator
from typing import NamedTuple

logger = logging.getLogger(__name__)

QUARANTINE = "quarantine"
PARTIAL_SUFFIX = ".partial"
# A stored Item's file name: its sha256 in hex, then the source's suffix, if any.
ITEM_NAME = re.compile(r"(?P<hash>[0-9a-f]{64})(\.[^.]+)?")
SHARD_NAME = re.compile(r"[0-9a-f]{2}")

# r--r--r--: an Item is never edited in place (mkstemp creates files as 0600).
STORED_ITEM_MODE = 0o444


def write_durably(target: pathlib.Path, data: bytes) -> None:
    """Write `data` read-only to `target` so that `target` is never seen half-written.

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


class ShardNotAFolderError(NotADirectoryError):
    """A shard of an Item Store is a link or a file, not a plain folder."""


def entry_kind(path: pathlib.Path) -> str:
    """Say what is at `path`, for messages: "a file", "a link to a folder", ..."""
    if path.is_symlink():
        if path.is_dir():
            return "a link to a folder"
        return "a link to a file" if path.exists() else "a broken link"
    if path.is_dir():
        return "a folder"
    return "a file" if path.is_file() else "something other than a file or folder"


def quarantine(stored: pathlib.Path, store_root: pathlib.Path) -> pathlib.Path:
    """Move a bad stored entry to `<store_root>/quarantine/`; return its new path.

    The entry may be a file, a link or a folder. Nothing already in quarantine
    is overwritten: each name is claimed by creating it exclusively, and a name
    already taken moves on to the next number (`<name>.1`, `<name>.2`, ...).
    Raise `FileNotFoundError`, claiming no name, if `stored` is gone.
    """
    folder = store_root / QUARANTINE
    folder.mkdir(exist_ok=True)
    is_folder = _is_real_folder(stored)
    destination = _claim_name(folder, stored.name, is_folder=is_folder)
    try:
        stored.replace(destination)
    except BaseException:
        if is_folder:
            destination.rmdir()
        else:
            destination.unlink(missing_ok=True)
        raise
    return destination


def _claim_name(folder: pathlib.Path, name: str, *, is_folder: bool) -> pathlib.Path:
    """Create the first free one of `name`, `name.1`, ... and return it.

    A folder is claimed as an empty folder, anything else as an empty file, so
    that the entry can then be renamed over its claim.
    """
    attempt = 0
    while True:
        candidate = folder / (name if attempt == 0 else f"{name}.{attempt}")
        try:
            if is_folder:
                candidate.mkdir()
            else:
                flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
                os.close(os.open(candidate, flags, 0o600))
        except FileExistsError:
            attempt += 1
        else:
            return candidate


class StoreEntry(NamedTuple):
    """One thing found in an Item Store by `iter_store`."""

    path: pathlib.Path
    # The shard folder (`<two hex digits>`) holding it, if it is a regular file
    # in one, so possibly an Item; None for anything else.
    shard: str | None


def iter_store(store_root: pathlib.Path) -> Iterator[StoreEntry]:
    """Yield everything in an Item Store except its quarantine, in path order.

    Each regular file in a shard folder is yielded with that shard. Anything
    else, such as a folder or link inside a shard, or anything directly under
    the root (including a link named like a shard), is yielded with no shard
    and not looked into.
    """
    for entry in sorted(store_root.iterdir()):
        if entry.name == QUARANTINE:
            continue
        if _is_real_folder(entry) and SHARD_NAME.fullmatch(entry.name) is not None:
            for stored in sorted(entry.iterdir()):
                yield StoreEntry(
                    stored, entry.name if _is_regular_file(stored) else None
                )
        else:
            yield StoreEntry(entry, None)


def name_hash(stored: pathlib.Path) -> str | None:
    """Return the hash an Item's file name declares, or None if not named like one.

    An Item is named `<64 hex digits><suffix>`, the suffix at most one `.xyz`.
    """
    named = ITEM_NAME.fullmatch(stored.name)
    return None if named is None else named["hash"]


def holds_hash(stored: pathlib.Path, file_hash: str) -> bool:
    """Return whether a stored file's content has this sha256.

    A file that can't be read can't be vouched for, so it doesn't.
    """
    try:
        content = stored.read_bytes()
    except PermissionError:
        return False
    return hashlib.sha256(content).hexdigest() == file_hash


def _is_regular_file(path: pathlib.Path) -> bool:
    """Return whether `path` is a regular file itself, not a link to one."""
    return path.is_file() and not path.is_symlink()


def _is_real_folder(path: pathlib.Path) -> bool:
    """Return whether `path` is a folder itself, not a link to one."""
    return path.is_dir() and not path.is_symlink()


def _refuse_a_shard_that_is_not_a_folder(shard: pathlib.Path) -> None:
    """Raise `ShardNotAFolderError` if `shard` exists but isn't a plain folder."""
    if os.path.lexists(shard) and not _is_real_folder(shard):
        msg = (
            f"{shard} is {entry_kind(shard)}, not a folder. An Item Store must be "
            "plain folders: to move it, move the whole store and link its root "
            "instead."
        )
        raise ShardNotAFolderError(msg)


def store_item(path: pathlib.Path, store_root: pathlib.Path) -> str:
    """Copy one Item into the store unless an intact copy is already there.

    The bytes stored are the bytes hashed, read once. A stored copy that is
    already there is re-hashed. If intact, it is left as is, except that it is
    made read-only if it isn't (as in a store written before Items were). If it
    no longer matches its name, it is quarantined, a warning names where it
    went, and it is written afresh from `path`; so is one that can't be read.
    Anything else at its path, such as a folder or a link, is quarantined the
    same way. Return the sha256 of `path`'s content.

    Raise `ShardNotAFolderError`, changing nothing, if the Item's shard is a
    link or a file rather than a plain folder.
    """
    data = path.read_bytes()
    file_hash = hashlib.sha256(data).hexdigest()
    target = store_root / file_hash[:2] / f"{file_hash}{path.suffix}"
    _refuse_a_shard_that_is_not_a_folder(target.parent)
    if _is_regular_file(target) and holds_hash(target, file_hash):
        if stat.S_IMODE(target.stat().st_mode) != STORED_ITEM_MODE:
            target.chmod(STORED_ITEM_MODE)
        return file_hash
    if os.path.lexists(target):
        quarantined = quarantine(target, store_root)
        logger.warning(
            "Stored Item %s was not a file matching its hash; moved it to %s and "
            "rewrote it from %s",
            target,
            quarantined,
            path,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    write_durably(target, data)
    return file_hash


class MissingItemError(FileNotFoundError):
    """No stored Item in the Item Store has this hash."""


def find_item(store_root: pathlib.Path, file_hash: str) -> pathlib.Path:
    """Return where the Item Store at `store_root` keeps the Item with this hash.

    An Item is stored under its hash with its source's suffix, if any, which a
    Manifest doesn't record; any suffix is accepted. Of Duplicates (the same
    hash under two suffixes) the first by name is returned: their content is
    the same. This finds the file without re-hashing it; `verify_store` checks
    content. Raise `MissingItemError` if there is none.
    """
    shard = store_root / file_hash[:2]
    if _is_real_folder(shard):
        for stored in sorted(shard.iterdir()):
            if name_hash(stored) == file_hash and _is_regular_file(stored):
                return stored
    msg = f"No Item with hash {file_hash} in the Item Store at {store_root}"
    raise MissingItemError(msg)
