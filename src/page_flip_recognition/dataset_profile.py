"""page-flip's part of the Dataset Profile: its provider's split and its choices.

The provider's `training/` and `testing/` folders are page-flip's Waves. Their
split shares almost every Recording, so it leaks (ADR 0002); page-flip keeps
it as a variant to measure that leak. Drawing grouped Splits and naming a
Holdout belong to the ML Framework (ADR 0006, #6). Which Split Strategies to
judge, and by which thresholds, is page-flip's choice (`PROFILE_POLICY`).
"""

import pathlib
from collections.abc import Callable, Sequence
from fractions import Fraction

import numpy as np
import pandas as pd
from ml_framework.embeddings import embed_images
from ml_framework.profile import (
    DatasetProfile,
    ProfilePolicy,
    SetName,
    SplitStrategy,
    StrategyFallback,
    Unit,
    profile_dataset,
)

from page_flip_recognition.source_dataset import ingest_source_dataset

# Each provider folder (Wave) and the set of the provider's split it becomes.
PROVIDER_SET_BY_WAVE = {"training": SetName.TRAINING, "testing": SetName.TEST}

# #5's holdout Split Strategies, at least 30 examples per label per set, and a
# flag when 60/20/20 is viable but 70/10/20 isn't. #5 also judged five-fold
# cross-validation; it isn't offered for training a neural network, which
# every Architecture page-flip trains is (ML Framework ADR 0007), so it is
# not judged.
PROFILE_POLICY = ProfilePolicy(
    split_strategies=(
        SplitStrategy(
            name="70/10/20",
            shares={
                SetName.TRAINING: Fraction(7, 10),
                SetName.VALIDATION: Fraction(1, 10),
                SetName.TEST: Fraction(2, 10),
            },
        ),
        SplitStrategy(
            name="60/20/20",
            shares={
                SetName.TRAINING: Fraction(6, 10),
                SetName.VALIDATION: Fraction(2, 10),
                SetName.TEST: Fraction(2, 10),
            },
        ),
    ),
    imbalance_tolerance=0.10,
    min_examples_per_set=30,
    fallback=StrategyFallback(preferred="70/10/20", fallback="60/20/20"),
)


def with_provider_split(manifest: pd.DataFrame) -> pd.DataFrame:
    """Return `manifest` with a `set` column: the provider's split, by Wave."""
    return manifest.assign(set=manifest["wave"].map(PROVIDER_SET_BY_WAVE))


def profile_source_dataset(
    source_root: pathlib.Path,
    store_root: pathlib.Path,
    *,
    embed: Callable[[Sequence[pathlib.Path]], np.ndarray] = embed_images,
) -> dict[Unit, DatasetProfile]:
    """Profile the Source Dataset under the provider's split, per Frame and Recording.

    Ingests every Frame into the Item Store at `store_root`, embeds each with
    `embed` (pretrained ResNet-18 by default), and profiles both Units under
    `PROFILE_POLICY`.
    """
    manifest = with_provider_split(ingest_source_dataset(source_root, store_root))
    embeddings = embed([source_root / path for path in manifest["original_path"]])
    return {
        unit: profile_dataset(
            manifest, unit=unit, policy=PROFILE_POLICY, embeddings=embeddings
        )
        for unit in Unit
    }
