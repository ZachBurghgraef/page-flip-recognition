"""Ingest page-flip's Source Dataset into an Item Store and build its Manifest.

Storing Items and hashing Manifests are the ML Framework's, tested at their own
seams in packages/ml-framework/tests. These tests cover what page-flip adds:
reading each Frame's label, Recording (its Group) and Wave off its path.

Tests run on the tiny committed tree in `tests/fixtures/source_dataset` (see
`make_source_dataset.py` there) or on noise trees from `ml_framework.testing`,
never on the real data.
"""

import importlib
import pathlib

import pytest
from ml_framework.manifest import manifest_hash
from ml_framework.testing import snapshot_files, stored_path, tamper, write_noise_images

from page_flip_recognition import paths
from page_flip_recognition.source_dataset import (
    NoFramesFoundError,
    SourceLayoutError,
    ingest_source_dataset,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "source_dataset"
# Six fixture Frames, two of them with the same content.
DISTINCT_FRAME_FILES = 5


@pytest.fixture
def store_root(tmp_path: pathlib.Path) -> pathlib.Path:
    """Give each test an empty Item Store."""
    return tmp_path / "item-store"


def test_manifest_has_one_record_per_frame(store_root: pathlib.Path) -> None:
    """A Frame's label, Group (Recording), frame index and Wave come from its path."""
    manifest = ingest_source_dataset(FIXTURE, store_root)

    records = {
        record.original_path: (
            record.label,
            record.group,
            record.frame_index,
            record.wave,
        )
        for record in manifest.itertuples()
    }
    assert records == {
        "training/flip/0001_000000001.jpg": ("Flip", "flip/0001", 1, "training"),
        "training/flip/0001_000000002.jpg": ("Flip", "flip/0001", 2, "training"),
        "training/flip/0005_000000003.jpg": ("Flip", "flip/0005", 3, "training"),
        "training/notflip/0005_000000001.jpg": (
            "Not-flip",
            "notflip/0005",
            1,
            "training",
        ),
        "testing/flip/0001_000000004.jpg": ("Flip", "flip/0001", 4, "testing"),
        "testing/notflip/0005_000000002.jpg": (
            "Not-flip",
            "notflip/0005",
            2,
            "testing",
        ),
    }


def test_identical_frames_are_stored_once(store_root: pathlib.Path) -> None:
    """Six Frames, two with the same content: five stored files, keyed by sha256."""
    manifest = ingest_source_dataset(FIXTURE, store_root)

    hashes = dict(zip(manifest.original_path, manifest.file_hash, strict=True))
    # Expected values from `sha256sum` over the fixture files.
    white = "f6172e7b0b0da8cd1c0f7beb28f1a3e18a9e7f4d38449436d998ea4c8556c008"
    assert hashes["training/notflip/0005_000000001.jpg"] == white
    assert hashes["testing/notflip/0005_000000002.jpg"] == white
    assert hashes["training/flip/0001_000000001.jpg"] == (
        "b17d85ca321e9949c95e6a85e5a1bfb8c075ef41740794250207534f7619f454"
    )

    stored = snapshot_files(store_root)
    assert len(stored) == DISTINCT_FRAME_FILES
    source_contents = {p.read_bytes() for p in FIXTURE.rglob("*.jpg")}
    assert {content for content, _ in stored.values()} == source_contents


def test_ingesting_twice_changes_nothing(store_root: pathlib.Path) -> None:
    """A second ingest adds no files, rewrites none, and returns the same Manifest."""
    first = ingest_source_dataset(FIXTURE, store_root)
    store_after_first = snapshot_files(store_root)

    second = ingest_source_dataset(FIXTURE, store_root)

    assert snapshot_files(store_root) == store_after_first
    assert second.equals(first)


# Expected value from `sha256sum` over the fixture file.
FRAME_HASH = "b17d85ca321e9949c95e6a85e5a1bfb8c075ef41740794250207534f7619f454"
FRAME_SOURCE = FIXTURE / "training" / "flip" / "0001_000000001.jpg"


@pytest.mark.parametrize(
    "bad_bytes",
    [
        pytest.param(b"not the Frame any more", id="overwritten"),
        pytest.param(FRAME_SOURCE.read_bytes()[:100], id="truncated"),
    ],
)
def test_reingest_repairs_a_corrupted_frame(
    store_root: pathlib.Path, bad_bytes: bytes
) -> None:
    """A stored Frame overwritten or cut short is repaired by the next ingest.

    The Manifest is unchanged and the bad copy is kept in quarantine.
    """
    first = ingest_source_dataset(FIXTURE, store_root)
    stored = stored_path(store_root, FRAME_HASH, ".jpg")
    tamper(stored, bad_bytes)

    second = ingest_source_dataset(FIXTURE, store_root)

    assert second.equals(first)
    assert stored.read_bytes() == FRAME_SOURCE.read_bytes()
    quarantined = snapshot_files(store_root / "quarantine")
    assert [content for content, _ in quarantined.values()] == [bad_bytes]


def test_source_folder_is_never_modified(store_root: pathlib.Path) -> None:
    """The Source Dataset is read, never written."""
    before = snapshot_files(FIXTURE)

    ingest_source_dataset(FIXTURE, store_root)

    assert snapshot_files(FIXTURE) == before


def test_manifest_hash_is_pinned_for_the_fixture(store_root: pathlib.Path) -> None:
    """The fixture's Manifest has a known hash, stable across runs and machines.

    The expected value is `sha256sum` over the canonical CSV written out by hand:
    header `file_hash,frame_index,group,label,original_path,wave` (columns sorted
    by name), then one line per fixture Frame sorted by those columns, each line
    ending in a Unix newline. If this changes, every logged digest changes too.
    """
    manifest = ingest_source_dataset(FIXTURE, store_root)

    assert manifest_hash(manifest) == (
        "429a2fbf4410bf5a189114406daff0a7ad4675c3230209e0aa6440d356ae94ca"
    )


def test_ingest_needs_a_store_root() -> None:
    """There is no default Item Store: the caller must say where Frames go."""
    with pytest.raises(TypeError, match="store_root"):
        ingest_source_dataset(FIXTURE)  # type: ignore[call-arg]


def test_page_flips_item_store_is_under_the_repo_root_not_the_working_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Page-flip's own store root names the same folder from any working dir.

    The paths module is reloaded after the chdir, so its paths are worked out
    afresh from the new working directory, not remembered from import time.
    """
    monkeypatch.chdir(tmp_path)

    reloaded = importlib.reload(paths)

    assert reloaded.ITEM_STORE_ROOT == REPO_ROOT / "outputs" / "item-store"


def test_a_source_with_no_frames_raises(
    tmp_path: pathlib.Path, store_root: pathlib.Path
) -> None:
    """An empty Source Dataset raises an error naming the folder, not a KeyError."""
    empty = tmp_path / "empty-source"
    (empty / "training" / "flip").mkdir(parents=True)

    with pytest.raises(NoFramesFoundError, match="empty-source"):
        ingest_source_dataset(empty, store_root)


def test_recordings_are_counted_per_label_across_waves(
    tmp_path: pathlib.Path, store_root: pathlib.Path
) -> None:
    """A prefix shared across Waves is one Recording; across labels it is two."""
    frames_per_recording = 3
    recordings = {
        "flip": ["0001", "0002", "0003"],
        "notflip": ["0001", "0004"],
    }
    paths = [
        f"{wave}/{label_folder}/{prefix}_{index:09d}.jpg"
        for label_folder, prefixes in recordings.items()
        for prefix in prefixes
        for wave in ("training", "testing")
        for index in range(frames_per_recording)
    ]
    source = tmp_path / "source"
    write_noise_images(source, paths)

    manifest = ingest_source_dataset(source, store_root)

    n_recordings = sum(len(prefixes) for prefixes in recordings.values())
    assert len(manifest) == len(paths)
    # flip/0001 and notflip/0001 are two Recordings, so none collapse.
    assert manifest.group.nunique() == n_recordings
    assert manifest.groupby("label").group.nunique().to_dict() == {
        "Flip": 3,
        "Not-flip": 2,
    }


@pytest.mark.parametrize(
    "misfit",
    [
        "training/maybe/0001_000000001.jpg",  # unknown label folder
        "training/flip/0001.jpg",  # no frame index
        "training/flip/0001_0002_000000001.jpg",  # two underscores
        "training/flip/0001_first.jpg",  # frame index isn't a number
    ],
)
def test_a_file_that_does_not_fit_the_layout_raises_before_anything_is_stored(
    tmp_path: pathlib.Path, store_root: pathlib.Path, misfit: str
) -> None:
    """The error names the file, and no Frame is stored from a misfit source."""
    source = tmp_path / "source"
    write_noise_images(source, ["training/flip/0001_000000001.jpg", misfit])

    with pytest.raises(SourceLayoutError, match=misfit):
        ingest_source_dataset(source, store_root)

    assert snapshot_files(store_root) == {}
