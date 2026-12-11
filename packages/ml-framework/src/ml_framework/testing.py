"""Test helpers: noise-image trees, file snapshots, Item Store damage, Search Spaces.

Noise trees test how a system works without real data; snapshots show what a
step added, removed or rewrote; `stored_path` and `tamper` find a stored Item
and damage it the way an accidental edit, truncation or bit rot would;
`sample_search_space` draws the points a Study's Trials could be given.

Nothing here knows about any one Project's layout or file names: callers pass
the relative paths they need (or build them with `paths_per_folder`). Any
Project-specific naming, such as a Group prefix, is built by the caller.
"""

import pathlib
import warnings
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import optuna
from PIL import Image

from ml_framework.architectures import SearchSpace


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


def snapshot_files(root: pathlib.Path) -> dict[pathlib.Path, tuple[bytes, int]]:
    """Map every file under `root` (by relative path) to its content and mtime_ns.

    Two equal snapshots mean nothing was added, removed, rewritten or touched.
    """
    return {
        path.relative_to(root): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }


def stored_path(root: pathlib.Path, file_hash: str, suffix: str) -> pathlib.Path:
    """Return where an Item Store at `root` keeps the Item with this hash and suffix.

    Written out here, not taken from `ml_framework.item_store`, so a test using
    it checks the store's layout instead of repeating it.
    """
    return root / file_hash[:2] / f"{file_hash}{suffix}"


def tamper(path: pathlib.Path, content: bytes) -> None:
    """Overwrite a (possibly read-only) file in place with `content`."""
    path.chmod(0o600)
    path.write_bytes(content)


def quarantine_path(root: pathlib.Path, name: str) -> pathlib.Path:
    """Return where an Item Store at `root` keeps the quarantined file `name`.

    Written out here, like `stored_path`, so tests check the layout.
    """
    return root / "quarantine" / name


def quarantined_contents(root: pathlib.Path) -> list[bytes]:
    """Return the content of every file in `root`'s quarantine, in file-name order."""
    folder = quarantine_path(root, "")
    if not folder.is_dir():
        return []
    return [path.read_bytes() for path in sorted(folder.iterdir()) if path.is_file()]


def sample_search_space(
    search_space: SearchSpace, *, n_points: int, seed: int = 0
) -> list[dict[str, Any]]:
    """Draw `n_points` points of `search_space` as a Study's Trials would get them.

    Each point is drawn by an Optuna Trial of a throwaway in-memory Study with
    a seeded random sampler, through `SearchSpace.suggest`, so bounds Optuna
    can't sample raise here as they would in a Study. A warning raises too,
    such as Optuna's about a Choice option that a Study's persistent storage
    can't keep. The same seed gives the same points.
    """
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return [search_space.suggest(study.ask()) for _ in range(n_points)]
