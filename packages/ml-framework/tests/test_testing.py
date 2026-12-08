"""Test helpers: noise-image trees of any size and layout, and file snapshots."""

import os
import pathlib

from PIL import Image

from ml_framework.testing import paths_per_folder, snapshot_files, write_noise_images


def test_paths_per_folder_puts_the_requested_number_in_each_folder() -> None:
    """Counts per folder decide the tree; the file names are just numbered."""
    paths = paths_per_folder({"a/x": 2, "b": 1, "empty": 0})

    assert paths == ["a/x/000000.jpg", "a/x/000001.jpg", "b/000000.jpg"]


def test_write_noise_images_writes_distinct_images_of_the_requested_size(
    tmp_path: pathlib.Path,
) -> None:
    """Every path becomes a decodable JPEG of the given size, none alike."""
    paths = ["a/000000.jpg", "a/000001.jpg", "b/c/000000.jpg"]

    written = write_noise_images(tmp_path, paths, size=(12, 7))

    assert written == [tmp_path / p for p in paths]
    for path in written:
        with Image.open(path) as image:
            assert image.format == "JPEG"
            assert image.size == (12, 7)
    assert len({p.read_bytes() for p in written}) == len(paths)


def test_write_noise_images_is_reproducible_from_its_seed(
    tmp_path: pathlib.Path,
) -> None:
    """The same seed gives the same bytes; another seed gives different ones."""
    paths = ["000000.jpg", "000001.jpg"]

    first = write_noise_images(tmp_path / "1", paths, seed=7)
    again = write_noise_images(tmp_path / "2", paths, seed=7)
    other = write_noise_images(tmp_path / "3", paths, seed=8)

    def contents(files: list[pathlib.Path]) -> list[bytes]:
        return [f.read_bytes() for f in files]

    assert contents(first) == contents(again)
    assert contents(first) != contents(other)


def test_a_snapshot_maps_each_file_to_its_content_and_modification_time(
    tmp_path: pathlib.Path,
) -> None:
    """Files in subfolders count, keyed by path relative to the root; folders don't."""
    (tmp_path / "sub" / "empty").mkdir(parents=True)
    (tmp_path / "a.txt").write_bytes(b"one")
    (tmp_path / "sub" / "b.txt").write_bytes(b"two")
    os.utime(tmp_path / "a.txt", ns=(1, 1_000))
    os.utime(tmp_path / "sub" / "b.txt", ns=(1, 2_000))

    assert snapshot_files(tmp_path) == {
        pathlib.Path("a.txt"): (b"one", 1_000),
        pathlib.Path("sub/b.txt"): (b"two", 2_000),
    }


def test_a_snapshot_of_a_missing_folder_is_empty(tmp_path: pathlib.Path) -> None:
    """A store that was never written to has nothing in it."""
    assert snapshot_files(tmp_path / "never-made") == {}
