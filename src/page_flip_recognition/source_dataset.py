"""Ingest page-flip's Source Dataset into an Item Store and build its Manifest.

The ML Framework stores the Items and hashes the Manifest. This module is the
page-flip part: each Frame's label, Recording (its Group) and Wave are read off
`<wave>/<flip|notflip>/<prefix>_<frame index>.jpg` (ADR 0002, ADR 0005).
"""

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
    "group",
    "frame_index",
    "wave",
]


class NoFramesFoundError(ValueError):
    """The Source Dataset folder holds no Frames."""


class SourceLayoutError(ValueError):
    """A file in the Source Dataset folder doesn't fit its expected layout."""


def ingest_source_dataset(
    source_root: pathlib.Path,
    store_root: pathlib.Path,
) -> pd.DataFrame:
    """Store every Frame under `source_root` once and return the Manifest.

    `store_root` is the Item Store's root; page-flip's own is
    `page_flip_recognition.paths.ITEM_STORE_ROOT`.
    """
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
    """Read a Frame's label, Recording (its Group), frame index and Wave off its path.

    Raise `SourceLayoutError` naming the file if it doesn't fit
    `<wave>/<flip|notflip>/<prefix>_<frame index>.jpg`.
    """
    relative = path.relative_to(source_root)
    wave, label_folder, _ = relative.parts
    stem = FRAME_STEM.fullmatch(path.stem)
    if label_folder not in LABEL_BY_FOLDER or stem is None:
        msg = (
            f"{relative.as_posix()} does not fit "
            "<wave>/<flip|notflip>/<prefix>_<frame index>.jpg"
        )
        raise SourceLayoutError(msg)
    prefix, frame_index = stem["prefix"], stem["frame_index"]
    return {
        "original_path": relative.as_posix(),
        "label": LABEL_BY_FOLDER[label_folder],
        "group": f"{label_folder}/{prefix}",
        "frame_index": int(frame_index),
        "wave": wave,
    }
