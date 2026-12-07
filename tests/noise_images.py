"""Write trees of random-noise JPEGs, to test how a system works without real data.

Nothing here knows about any one dataset's layout or file names: callers pass
the relative paths they need (or build them with `paths_per_folder`). Any
project-specific naming, such as a Recording prefix, is built by the caller.
"""

import pathlib
from collections.abc import Iterable, Mapping

import numpy as np
from PIL import Image


def paths_per_folder(counts: Mapping[str, int]) -> list[str]:
    """Return `count` numbered `.jpg` paths per folder, folders in the given order."""
    return [
        f"{folder}/{index:06d}.jpg"
        for folder, count in counts.items()
        for index in range(count)
    ]


def write_noise_images(
    root: pathlib.Path,
    relative_paths: Iterable[str],
    *,
    size: tuple[int, int] = (16, 16),
    seed: int = 0,
) -> list[pathlib.Path]:
    """Write one RGB noise JPEG of `size` (width, height) at each path under `root`.

    The same seed and paths give byte-identical files. Return the written paths.
    """
    rng = np.random.default_rng(seed)
    width, height = size
    written = []
    for relative in relative_paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(path, format="JPEG", quality=90)
        written.append(path)
    return written
