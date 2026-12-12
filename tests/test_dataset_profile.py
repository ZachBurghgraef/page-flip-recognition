"""page-flip's Dataset Profile: the provider's split, in Frames and Recordings (#5).

The profile itself is the ML Framework's, tested in packages/ml-framework/tests.
These tests cover page-flip's data and choices: the committed fixture tree, the
entry point that profiles a Source Dataset, and the real Source Dataset when it
is present (the real-data test is skipped otherwise). Embeddings use untrained
weights (`weights=None`), so nothing is downloaded.
"""

import functools
import json
import os
import pathlib

import pandas as pd
import pytest
from ml_framework.embeddings import embed_images
from ml_framework.profile import DatasetProfile, Unit, profile_dataset

from page_flip_recognition import paths
from page_flip_recognition.dataset_profile import (
    PROFILE_POLICY,
    profile_source_dataset,
    with_provider_split,
)
from page_flip_recognition.profile_source_dataset import main
from page_flip_recognition.source_dataset import ingest_source_dataset

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "source_dataset"
# The real Source Dataset: PAGE_FLIP_SOURCE_DATASET if set (say, from a git
# worktree, which has no data), else the repo's own data/raw/images.
SOURCE_DATASET = pathlib.Path(
    os.environ.get("PAGE_FLIP_SOURCE_DATASET", paths.REPO_ROOT / "data/raw/images")
)
UNTRAINED_EMBED = functools.partial(embed_images, weights=None)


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


def test_page_flip_judges_issue_5s_three_split_strategies() -> None:
    """70/10/20, 60/20/20 and cross-validation (20% Test, five folds)."""
    assert {
        strategy.name: {str(s): str(share) for s, share in strategy.shares.items()}
        for strategy in PROFILE_POLICY.split_strategies
    } == {
        "70/10/20": {"training": "7/10", "validation": "1/10", "test": "1/5"},
        "60/20/20": {"training": "3/5", "validation": "1/5", "test": "1/5"},
        "cross-validation": {
            "training": "16/25",
            "validation": "4/25",
            "test": "1/5",
        },
    }
    assert PROFILE_POLICY.fallback is not None
    assert (PROFILE_POLICY.fallback.preferred, PROFILE_POLICY.fallback.fallback) == (
        "70/10/20",
        "60/20/20",
    )


def test_profile_source_dataset_profiles_frames_and_recordings(
    tmp_path: pathlib.Path,
) -> None:
    """Fixture Recordings: flip/0001, flip/0005, notflip/0005, so 2/3 Flip."""
    profiles = profile_source_dataset(FIXTURE, tmp_path, embed=UNTRAINED_EMBED)

    assert set(profiles) == {Unit.ITEM, Unit.GROUP}
    assert profiles[Unit.ITEM].class_balance["Flip"] == pytest.approx(4 / 6)
    assert profiles[Unit.GROUP].class_balance["Flip"] == pytest.approx(2 / 3)
    assert profiles[Unit.ITEM].leaking is True
    assert profiles[Unit.ITEM].policy == PROFILE_POLICY
    assert profiles[Unit.ITEM].effective_sample_size is not None
    assert profiles[Unit.ITEM].diversity is not None


def test_the_command_line_writes_both_profiles_as_json(tmp_path: pathlib.Path) -> None:
    """`python -m page_flip_recognition.profile_source_dataset` on the fixture."""
    out = tmp_path / "profile.json"

    main(
        [
            str(FIXTURE),
            "--store-root",
            str(tmp_path / "store"),
            "--out",
            str(out),
            "--untrained-weights",
        ]
    )

    written = json.loads(out.read_text())
    assert set(written) == {"item", "group"}
    group = DatasetProfile.model_validate(written["group"])
    assert group.class_balance["Flip"] == pytest.approx(2 / 3)


@pytest.fixture(scope="module")
def real_manifest(tmp_path_factory: pytest.TempPathFactory) -> pd.DataFrame:
    """Ingest the real Source Dataset once, into a temporary Item Store."""
    store_root = tmp_path_factory.mktemp("item-store")
    return with_provider_split(ingest_source_dataset(SOURCE_DATASET, store_root))


@pytest.mark.integration
@pytest.mark.skipif(
    not SOURCE_DATASET.is_dir(), reason=f"no Source Dataset at {SOURCE_DATASET}"
)
@pytest.mark.parametrize(
    ("unit", "flip_share", "imbalanced", "viable"),
    [
        # 1452 Flip Frames of 2989: 48.6%, inside 45-55%. Even 70/10/20's
        # Validation set holds floor(1452 / 10) = 145 Flip Frames.
        (Unit.ITEM, 0.486, False, {"70/10/20", "60/20/20", "cross-validation"}),
        # 65 Flip Recordings of 117 (65 + 52): 55.6%, outside 45-55%. 60/20/20
        # gives floor(52 / 5) = 10 Not-flip Recordings in Validation and Test.
        (Unit.GROUP, 0.556, True, set()),
    ],
)
def test_the_real_data_is_balanced_in_frames_but_not_in_recordings(
    real_manifest: pd.DataFrame,
    unit: Unit,
    flip_share: float,
    *,
    imbalanced: bool,
    viable: set[str],
) -> None:
    """Counts from listing the provider's folders by hand (ADR 0002)."""
    profile = profile_dataset(real_manifest, unit=unit, policy=PROFILE_POLICY)

    assert round(profile.class_balance["Flip"], 3) == flip_share
    assert profile.imbalanced is imbalanced
    assert profile.leaking is True
    assert {name for name, v in profile.split_viability.items() if v.viable} == viable
    assert profile.needs_fallback_strategy is False
