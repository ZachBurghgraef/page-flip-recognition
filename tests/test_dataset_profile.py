"""page-flip's Dataset Profile: the provider's split, in Frames and Recordings (#5).

The profile itself is the ML Framework's, tested in packages/ml-framework/tests.
These tests cover page-flip's data: the committed fixture tree, and the real
Source Dataset when it is present (the real-data test is skipped otherwise).
"""

import os
import pathlib

import pytest
from ml_framework.profile import Unit, profile_dataset

from page_flip_recognition import paths
from page_flip_recognition.dataset_profile import with_provider_split
from page_flip_recognition.source_dataset import ingest_source_dataset

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "source_dataset"
# The real Source Dataset: PAGE_FLIP_SOURCE_DATASET if set (say, from a git
# worktree, which has no data), else the repo's own data/raw/images.
SOURCE_DATASET = pathlib.Path(
    os.environ.get("PAGE_FLIP_SOURCE_DATASET", paths.REPO_ROOT / "data/raw/images")
)


def test_the_providers_split_leaks(tmp_path: pathlib.Path) -> None:
    """Recordings flip/0001 and notflip/0005 have Frames in both provider folders."""
    manifest = with_provider_split(ingest_source_dataset(FIXTURE, tmp_path))

    profile = profile_dataset(manifest, unit=Unit.ITEM)

    assert profile.leaking is True
    assert profile.leaking_groups == ["flip/0001", "notflip/0005"]


def test_the_provider_folders_become_the_training_and_test_sets(
    tmp_path: pathlib.Path,
) -> None:
    """Fixture: four Frames in training/, two in testing/; no Validation set."""
    manifest = with_provider_split(ingest_source_dataset(FIXTURE, tmp_path))

    profile = profile_dataset(manifest, unit=Unit.ITEM)

    assert profile.examples_per_set == {
        "training": {"Flip": 3, "Not-flip": 1},
        "test": {"Flip": 1, "Not-flip": 1},
    }


@pytest.mark.skipif(
    not SOURCE_DATASET.is_dir(), reason=f"no Source Dataset at {SOURCE_DATASET}"
)
@pytest.mark.parametrize(
    ("unit", "flip_share", "imbalanced"),
    [
        # 1452 Flip Frames of 2989: 48.6%, inside 45-55%.
        (Unit.ITEM, 0.486, False),
        # 65 Flip Recordings of 117 (65 + 52): 55.6%, outside 45-55%.
        (Unit.GROUP, 0.556, True),
    ],
)
def test_the_real_data_is_balanced_in_frames_but_not_in_recordings(
    unit: Unit, flip_share: float, *, imbalanced: bool
) -> None:
    """Counts from listing the provider's folders by hand (ADR 0002).

    Ingests into page-flip's own Item Store (`paths.ITEM_STORE_ROOT`), which
    only ever adds files, so a re-run stores nothing new.
    """
    manifest = with_provider_split(
        ingest_source_dataset(SOURCE_DATASET, paths.ITEM_STORE_ROOT)
    )

    profile = profile_dataset(manifest, unit=unit)

    assert round(profile.class_balance["Flip"], 3) == flip_share
    assert profile.imbalanced is imbalanced
    assert profile.leaking is True
