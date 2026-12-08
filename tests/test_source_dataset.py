"""Ingest the Source Dataset into the frame store and hash its manifest.

Tests run on the tiny committed tree in `tests/fixtures/source_dataset` (see
`make_source_dataset.py` there) or on noise trees written by `noise_images`,
never on the real data.
"""

import pathlib

import pandas as pd
import pytest
from ml_framework.testing import write_noise_images

from page_flip_recognition.source_dataset import (
    NoFramesFoundError,
    SourceLayoutError,
    default_store_root,
    ingest_source_dataset,
    manifest_hash,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "source_dataset"
# Six fixture Frames, two of them with the same content.
DISTINCT_FRAME_FILES = 5


@pytest.fixture
def store_root(tmp_path: pathlib.Path) -> pathlib.Path:
    """Give each test an empty frame store."""
    return tmp_path / "frame-store"


def test_manifest_has_one_record_per_frame(store_root: pathlib.Path) -> None:
    """A Frame's label, Recording, frame index and provider set come from its path."""
    manifest = ingest_source_dataset(FIXTURE, store_root)

    records = {
        record.original_path: (
            record.label,
            record.recording_id,
            record.frame_index,
            record.provider_set,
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


def _stored_files(store_root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p for p in store_root.rglob("*") if p.is_file())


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

    stored = _stored_files(store_root)
    assert len(stored) == DISTINCT_FRAME_FILES
    source_contents = {p.read_bytes() for p in FIXTURE.rglob("*.jpg")}
    assert {p.read_bytes() for p in stored} == source_contents


def _snapshot(root: pathlib.Path) -> dict[pathlib.Path, tuple[bytes, int]]:
    """Every file under `root` with its content and modification time."""
    return {
        p.relative_to(root): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


def test_ingesting_twice_changes_nothing(store_root: pathlib.Path) -> None:
    """A second ingest adds no files, rewrites none, and returns the same manifest."""
    first = ingest_source_dataset(FIXTURE, store_root)
    store_after_first = _snapshot(store_root)

    second = ingest_source_dataset(FIXTURE, store_root)

    assert _snapshot(store_root) == store_after_first
    assert second.equals(first)


def test_source_folder_is_never_modified(store_root: pathlib.Path) -> None:
    """The Source Dataset is read, never written."""
    before = _snapshot(FIXTURE)

    ingest_source_dataset(FIXTURE, store_root)

    assert _snapshot(FIXTURE) == before


def test_manifest_hash_ignores_record_order(store_root: pathlib.Path) -> None:
    """The hash is over the manifest's content, not the order Records arrive in."""
    manifest = ingest_source_dataset(FIXTURE, store_root)
    shuffled = manifest.sample(frac=1, random_state=0).reset_index(drop=True)

    assert manifest_hash(shuffled) == manifest_hash(manifest)


def _large_manifest(n_records: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "file_hash": [f"{i:064x}" for i in range(n_records)],
            "original_path": [
                f"training/flip/0001_{i:09d}.jpg" for i in range(n_records)
            ],
            "label": "Flip",
            "recording_id": "flip/0001",
            "frame_index": range(n_records),
            "provider_set": "training",
        }
    )


@pytest.mark.parametrize(
    ("column", "new_value"),
    [
        ("file_hash", "f" * 64),
        ("original_path", "testing/flip/0001_999999999.jpg"),
        ("label", "Not-flip"),
        ("recording_id", "flip/0002"),
        ("frame_index", 999_999_999),
        ("provider_set", "testing"),
    ],
)
@pytest.mark.parametrize("record", [0, 5_000, 11_999])
def test_manifest_hash_changes_when_any_one_record_changes(
    record: int, column: str, new_value: object
) -> None:
    """Every field of every Record counts, past MLflow's 10,000-row digest limit."""
    manifest = _large_manifest(12_000)
    changed = manifest.copy()
    changed.loc[record, column] = new_value

    assert manifest_hash(changed) != manifest_hash(manifest)


def test_manifest_hash_is_pinned_for_the_fixture(store_root: pathlib.Path) -> None:
    """The hash is stable across runs and machines.

    The expected value is `sha256sum` over the canonical CSV written out by hand:
    header `file_hash,original_path,label,recording_id,frame_index,provider_set`,
    then one line per fixture Frame sorted by those columns, each line ending in
    a Unix newline. If this changes, every logged dataset digest changes with it.
    """
    manifest = ingest_source_dataset(FIXTURE, store_root)

    assert manifest_hash(manifest) == (
        "3fe599f452b0f541cde2035b0cd8c4b0b43d1bbb7c7d5c61883fea89e83a2d03"
    )


def test_default_store_root_is_under_the_repo_root_not_the_working_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running from another directory still finds the one shared frame store."""
    monkeypatch.chdir(tmp_path)

    assert default_store_root() == REPO_ROOT / "outputs" / "frame-store"


def test_a_source_with_no_frames_raises(
    tmp_path: pathlib.Path, store_root: pathlib.Path
) -> None:
    """An empty Source Dataset raises an error naming the folder, not a KeyError."""
    empty = tmp_path / "empty-source"
    (empty / "training" / "flip").mkdir(parents=True)

    with pytest.raises(NoFramesFoundError, match="empty-source"):
        ingest_source_dataset(empty, store_root)


def test_recordings_are_counted_per_label_across_provider_sets(
    tmp_path: pathlib.Path, store_root: pathlib.Path
) -> None:
    """A prefix shared across sets is one Recording; across labels it is two."""
    frames_per_recording = 3
    recordings = {
        "flip": ["0001", "0002", "0003"],
        "notflip": ["0001", "0004"],
    }
    paths = [
        f"{provider_set}/{label_folder}/{prefix}_{index:09d}.jpg"
        for label_folder, prefixes in recordings.items()
        for prefix in prefixes
        for provider_set in ("training", "testing")
        for index in range(frames_per_recording)
    ]
    source = tmp_path / "source"
    write_noise_images(source, paths)

    manifest = ingest_source_dataset(source, store_root)

    n_recordings = sum(len(prefixes) for prefixes in recordings.values())
    assert len(manifest) == len(paths)
    # flip/0001 and notflip/0001 are two Recordings, so none collapse.
    assert manifest.recording_id.nunique() == n_recordings
    assert manifest.groupby("label").recording_id.nunique().to_dict() == {
        "Flip": 3,
        "Not-flip": 2,
    }


def test_a_failed_write_leaves_no_frame_and_no_temp_file(
    store_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the disk fails mid-write, nothing half-written is left in the store."""

    def failing_fsync(_fd: int) -> None:
        raise OSError(5, "simulated I/O error")

    monkeypatch.setattr("os.fsync", failing_fsync)

    with pytest.raises(OSError, match="simulated I/O error"):
        ingest_source_dataset(FIXTURE, store_root)

    assert _stored_files(store_root) == []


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

    assert _stored_files(store_root) == []
