"""Test helpers: noise-image trees, file snapshots and Search Space samples."""

import os
import pathlib

import pytest
from PIL import Image

from ml_framework.architectures import Choice, FloatRange, SearchSpace
from ml_framework.testing import (
    paths_per_folder,
    quarantine_path,
    quarantined_contents,
    sample_search_space,
    snapshot_files,
    stored_path,
    tamper,
    write_noise_images,
)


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


def test_stored_path_follows_the_item_store_layout() -> None:
    """`<root>/<first two hex digits>/<hash><suffix>`, as ADR 0001 lays it out."""
    file_hash = "1d79a1e5b5dea3c32539506612ed38557a4a855687c8e3c31a395efc9273a738"

    path = stored_path(pathlib.Path("store"), file_hash, ".jpg")

    assert path == pathlib.Path(
        "store/1d/1d79a1e5b5dea3c32539506612ed38557a4a855687c8e3c31a395efc9273a738.jpg"
    )


def test_tamper_overwrites_a_read_only_file_in_place(tmp_path: pathlib.Path) -> None:
    """A read-only file gets new content at the same path, as an accidental edit."""
    path = tmp_path / "item.jpg"
    path.write_bytes(b"original")
    path.chmod(0o444)

    tamper(path, b"edited")

    assert snapshot_files(tmp_path).keys() == {pathlib.Path("item.jpg")}
    assert path.read_bytes() == b"edited"


def test_quarantine_path_is_under_the_store_roots_quarantine_folder() -> None:
    """`<root>/quarantine/<name>`, where the Item Store moves bad copies."""
    path = quarantine_path(pathlib.Path("store"), "abc.jpg.1")

    assert path == pathlib.Path("store/quarantine/abc.jpg.1")


def test_quarantined_contents_lists_every_bad_copy_in_name_order(
    tmp_path: pathlib.Path,
) -> None:
    """Contents of each quarantined file, sorted by file name; none when empty."""
    assert quarantined_contents(tmp_path) == []
    folder = tmp_path / "quarantine"
    folder.mkdir()
    names = ["a.jpg", "a.jpg.1", "a.jpg.2", "b.jpg", "c.jpg", "d.jpg", "e.jpg"]
    for index in (3, 0, 5, 1, 6, 2, 4):  # neither sorted nor reversed
        (folder / names[index]).write_bytes(f"copy {index}".encode())

    assert quarantined_contents(tmp_path) == [
        b"copy 0",
        b"copy 1",
        b"copy 2",
        b"copy 3",
        b"copy 4",
        b"copy 5",
        b"copy 6",
    ]


SPACE = SearchSpace(
    learning_rate=FloatRange(1e-5, 1e-2, log=True),
    width=Choice([32, 64]),
)


def test_sample_search_space_draws_reproducible_points_within_the_bounds() -> None:
    """Every point names every hyperparameter; the seed fixes the points."""
    points = sample_search_space(SPACE, n_points=10, seed=3)

    assert len(points) == 10  # noqa: PLR2004
    assert all(set(point) == {"learning_rate", "width"} for point in points)
    assert all(1e-5 <= point["learning_rate"] <= 1e-2 for point in points)  # noqa: PLR2004
    assert {point["width"] for point in points} <= {32, 64}
    assert sample_search_space(SPACE, n_points=10, seed=3) == points


def test_a_choice_a_studys_storage_cannot_keep_fails_sampling() -> None:
    """Optuna only warns about a list option; sampling for a test raises."""
    with pytest.raises(UserWarning, match="persistent storage"):
        sample_search_space(SearchSpace(sizes=Choice([[1, 2], [3]])), n_points=1)
