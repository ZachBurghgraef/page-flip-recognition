"""Ingest the Source Dataset into a hash-addressed frame store and build its manifest.

See ADR 0001: every Dataset Variant is a manifest over Frame files stored once.
"""

import hashlib
import pathlib
import re

import pandas as pd
from ml_framework.item_store import store_item

# <prefix>_<frame index>: the prefix names the Recording within its label folder.
FRAME_STEM = re.compile(r"(?P<prefix>[^_]+)_(?P<frame_index>\d+)")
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


class SourceLayoutError(ValueError):
    """A file in the Source Dataset folder doesn't fit its expected layout."""


def default_store_root() -> pathlib.Path:
    """Return `outputs/frame-store/` under the repo root, whatever the working dir.

    The repo root is the nearest folder above this module holding `pyproject.toml`.
    """
    for folder in pathlib.Path(__file__).resolve().parents:
        if (folder / "pyproject.toml").is_file():
            return folder / "outputs" / "frame-store"
    msg = f"No pyproject.toml above {__file__}; pass store_root explicitly."
    raise FileNotFoundError(msg)


def ingest_source_dataset(
    source_root: pathlib.Path,
    store_root: pathlib.Path | None = None,
) -> pd.DataFrame:
    """Store every Frame under `source_root` once and return the manifest.

    `store_root` defaults to `default_store_root()`.
    """
    if store_root is None:
        store_root = default_store_root()
    frame_paths = sorted(source_root.glob("*/*/*.jpg"))
    if not frame_paths:
        msg = f"No Frames found in {source_root}"
        raise NoFramesFoundError(msg)
    described = [_describe_frame(path, source_root) for path in frame_paths]
    records = [
        {"file_hash": store_item(path, store_root), **description}
        for path, description in zip(frame_paths, described, strict=True)
    ]
    return pd.DataFrame(records, columns=MANIFEST_COLUMNS)


def _describe_frame(path: pathlib.Path, source_root: pathlib.Path) -> dict:
    """Read a Frame's label, Recording, frame index and provider set off its path.

    Raise `SourceLayoutError` naming the file if it doesn't fit
    `<provider set>/<flip|notflip>/<prefix>_<frame index>.jpg`.
    """
    relative = path.relative_to(source_root)
    provider_set, label_folder, _ = relative.parts
    stem = FRAME_STEM.fullmatch(path.stem)
    if label_folder not in LABEL_BY_FOLDER or stem is None:
        msg = (
            f"{relative.as_posix()} does not fit "
            "<provider set>/<flip|notflip>/<prefix>_<frame index>.jpg"
        )
        raise SourceLayoutError(msg)
    prefix, frame_index = stem["prefix"], stem["frame_index"]
    return {
        "original_path": relative.as_posix(),
        "label": LABEL_BY_FOLDER[label_folder],
        "recording_id": f"{label_folder}/{prefix}",
        "frame_index": int(frame_index),
        "provider_set": provider_set,
    }


def manifest_hash(manifest: pd.DataFrame) -> str:
    """Return the sha256 of the manifest's canonical form, as a hex string.

    The canonical form is the manifest columns in a fixed order, one Record per
    CSV line, Records sorted by every column, with Unix line endings. Record
    order and index therefore don't count; every field of every Record does.
    MLflow's digest field takes at most 36 characters, so truncate the result
    when logging it.
    """
    canonical = (
        manifest[MANIFEST_COLUMNS]
        .sort_values(MANIFEST_COLUMNS)
        .to_csv(index=False, lineterminator="\n")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
