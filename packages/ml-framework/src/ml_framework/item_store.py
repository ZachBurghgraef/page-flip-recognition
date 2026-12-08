"""Keep each Item once, under the sha256 of its content (ADR 0001, ADR 0005).

An Item Store lives at a root the Project chooses; there is no default. Each
Item is stored at `<root>/<hash[:2]>/<hash><suffix>`, written durably, and never
rewritten once there. See docs/research/item-store-integrity.md.
"""

import hashlib
import os
import pathlib
import tempfile

# r--r--r--: an Item is never edited in place (mkstemp creates files as 0600).
STORED_ITEM_MODE = 0o444


def _write_durably(target: pathlib.Path, data: bytes) -> None:
    """Write `data` to `target` so that `target` is never seen half-written.

    The bytes go to a uniquely named temp file in the same folder, are fsynced,
    then renamed over `target`; the folder is fsynced so the rename survives a
    crash. See docs/research/item-store-integrity.md, section 6.2.
    """
    fd, partial_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".partial"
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


def store_item(path: pathlib.Path, store_root: pathlib.Path) -> str:
    """Copy one Item into the store unless its content is already there.

    The bytes stored are the bytes hashed, read once. Return their sha256.
    """
    data = path.read_bytes()
    file_hash = hashlib.sha256(data).hexdigest()
    target = store_root / file_hash[:2] / f"{file_hash}{path.suffix}"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_durably(target, data)
    return file_hash
