"""Ingest the Source Dataset into a hash-addressed frame store and build its manifest.

See ADR 0001: every Dataset Variant is a manifest over Frame files stored once.
"""

import hashlib
import pathlib
import shutil

import pandas as pd

LABEL_BY_FOLDER = {"flip": "Flip", "notflip": "Not-flip"}
MANIFEST_COLUMNS = [
    "file_hash",
    "original_path",
    "label",
    "recording_id",
    "frame_index",
    "provider_set",
]


class NoFramesFoundError(ValueError):
    """The Source Dataset folder holds no Frames."""


def default_store_root() -> pathlib.Path:
    """Return `outputs/frame-store/` under the repo root, whatever the working dir.

    The repo root is the nearest folder above this module holding `pyproject.toml`.
    """
    for folder in pathlib.Path(__file__).resolve().parents:
        if (folder / "pyproject.toml").is_file():
            return folder / "outputs" / "frame-store"
    msg = f"No pyproject.toml above {__file__}; pass store_root explicitly."
    raise FileNotFoundError(msg)


def _store_frame(path: pathlib.Path, store_root: pathlib.Path) -> str:
    """Copy one Frame into the store unless its content is already there.

    Return its sha256.
    """
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    target = store_root / file_hash[:2] / f"{file_hash}{path.suffix}"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.partial")
        shutil.copyfile(path, partial)
        partial.replace(target)
    return file_hash


def ingest_source_dataset(
    source_root: pathlib.Path,
    store_root: pathlib.Path | None = None,
) -> pd.DataFrame:
    """Store every Frame under `source_root` once and return the manifest.

    `store_root` defaults to `default_store_root()`.
    """
    if store_root is None:
        store_root = default_store_root()
    rows = []
    for path in sorted(source_root.glob("*/*/*.jpg")):
        relative = path.relative_to(source_root)
        provider_set, label_folder, _ = relative.parts
        prefix, index = path.stem.split("_")
        rows.append(
            {
                "file_hash": _store_frame(path, store_root),
                "original_path": relative.as_posix(),
                "label": LABEL_BY_FOLDER[label_folder],
                "recording_id": f"{label_folder}/{prefix}",
                "frame_index": int(index),
                "provider_set": provider_set,
            }
        )
    if not rows:
        msg = f"No Frames found in {source_root}"
        raise NoFramesFoundError(msg)
    return pd.DataFrame(rows)


def manifest_hash(manifest: pd.DataFrame) -> str:
    """Return the sha256 of the manifest's canonical form, as a hex string.

    The canonical form is the manifest columns in a fixed order, rows sorted by
    every column, written as CSV with Unix line endings. Row order and index
    therefore don't count; every field of every row does. MLflow's digest field
    takes at most 36 characters, so truncate the result when logging it.
    """
    canonical = (
        manifest[MANIFEST_COLUMNS]
        .sort_values(MANIFEST_COLUMNS)
        .to_csv(index=False, lineterminator="\n")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
