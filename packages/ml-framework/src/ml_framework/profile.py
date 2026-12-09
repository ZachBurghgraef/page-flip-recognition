"""The Dataset Profile: measurements and flags computed for a Dataset Variant.

A Manifest is profiled in a Unit: each example is one Item, or one whole Group.
The Manifest needs `label`, `group` and `set` columns; `set` holds the Split.
"""

import enum
from fractions import Fraction

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from ml_framework.diversity import (
    effective_sample_size_from_icc,
    intraclass_correlation,
    vendi_score,
)


class Unit(enum.StrEnum):
    """What one example is: a single Item, or a whole Group."""

    ITEM = "item"
    GROUP = "group"


class SetName(enum.StrEnum):
    """The sets of a Split, in the order they are reported."""

    TRAINING = "training"
    VALIDATION = "validation"
    TEST = "test"


# Each Split Strategy's share of the examples per set. Cross-validation takes a
# 20% Test set, then five folds over the rest: each fold's Validation part is
# a fifth of 80% and its Training part the other four fifths.
SPLIT_STRATEGIES: dict[str, dict[SetName, Fraction]] = {
    "70/10/20": {
        SetName.TRAINING: Fraction(70, 100),
        SetName.VALIDATION: Fraction(10, 100),
        SetName.TEST: Fraction(20, 100),
    },
    "60/20/20": {
        SetName.TRAINING: Fraction(60, 100),
        SetName.VALIDATION: Fraction(20, 100),
        SetName.TEST: Fraction(20, 100),
    },
    "cross-validation": {
        SetName.TRAINING: Fraction(80, 100) * Fraction(4, 5),
        SetName.VALIDATION: Fraction(80, 100) * Fraction(1, 5),
        SetName.TEST: Fraction(20, 100),
    },
}


class ManifestShapeError(ValueError):
    """The Manifest can't be profiled: an unknown set, or a Group with two labels."""


class SplitViability(BaseModel):
    """Whether one Split Strategy gives every label enough examples in every set.

    `expected_examples_per_set` is floor(set's share times the label's
    examples), counted in the profile's Unit. It is reported, never acted on.
    """

    model_config = ConfigDict(frozen=True)

    viable: bool
    expected_examples_per_set: dict[SetName, dict[str, int]]


class DatasetProfile(BaseModel):
    """The measurements and flags for one Dataset Variant, in one Unit."""

    model_config = ConfigDict(frozen=True)

    unit: Unit
    class_balance: dict[str, float]
    imbalance_tolerance: float
    imbalanced: bool
    examples_per_set: dict[SetName, dict[str, int]]
    class_balance_per_set: dict[SetName, dict[str, float]]
    leaking: bool
    leaking_groups: list[str]
    min_examples_per_set: int
    split_viability: dict[str, SplitViability]
    viable_at_60_20_20_not_70_10_20: bool
    effective_sample_size: float | None
    intraclass_correlation: float | None
    diversity: float | None


def profile_dataset(
    manifest: pd.DataFrame,
    *,
    unit: Unit,
    embeddings: np.ndarray | None = None,
    imbalance_tolerance: float = 0.10,
    min_examples_per_set: int = 30,
) -> DatasetProfile:
    """Return the Dataset Profile of `manifest`, counted in `unit`.

    The variant is imbalanced when any class's share falls outside the even
    share (1 / number of classes) by more than `imbalance_tolerance` of that
    share; a share on the band's edge is inside it. A Split Strategy is viable
    when every label is expected to have at least `min_examples_per_set`
    examples in every set.

    `embeddings`, one row per Record in Manifest order, give the effective
    sample size and the diversity (Vendi score). Both are over Items grouped by
    Group, whatever the Unit; without embeddings they are None.
    """
    _check_shape(manifest)
    if embeddings is not None and len(embeddings) != len(manifest):
        msg = f"{len(embeddings)} embeddings for {len(manifest)} Items"
        raise ManifestShapeError(msg)
    # Every per-label mapping is keyed by the label's text, so they line up.
    manifest = manifest.assign(label=manifest["label"].astype(str))
    counts = _examples(manifest, unit, ["label"])["label"].value_counts()
    shares = counts / counts.sum()
    per_set = _examples_per_set(manifest, unit, sorted(counts.index))
    leaking_groups = _groups_with_several(manifest, "set")
    viability = {
        strategy: _viability(counts, shares_per_set, min_examples_per_set)
        for strategy, shares_per_set in SPLIT_STRATEGIES.items()
    }
    return DatasetProfile(
        unit=unit,
        class_balance={str(label): float(share) for label, share in shares.items()},
        imbalance_tolerance=imbalance_tolerance,
        imbalanced=_imbalanced(counts, imbalance_tolerance),
        examples_per_set=per_set,
        class_balance_per_set={
            set_name: {
                label: count / sum(label_counts.values())
                for label, count in label_counts.items()
            }
            for set_name, label_counts in per_set.items()
        },
        leaking=bool(leaking_groups),
        leaking_groups=leaking_groups,
        min_examples_per_set=min_examples_per_set,
        split_viability=viability,
        viable_at_60_20_20_not_70_10_20=(
            viability["60/20/20"].viable and not viability["70/10/20"].viable
        ),
        **_embedding_measures(embeddings, list(manifest["group"])),
    )


def _check_shape(manifest: pd.DataFrame) -> None:
    """Refuse set names outside the Split, and Groups that carry two labels."""
    unknown_sets = sorted(set(manifest["set"]) - set(SetName))
    if unknown_sets:
        msg = f"Sets {unknown_sets} are not among {[str(s) for s in SetName]}"
        raise ManifestShapeError(msg)
    mixed = _groups_with_several(manifest, "label")
    if mixed:
        msg = f"Groups {mixed} carry more than one label"
        raise ManifestShapeError(msg)


def _groups_with_several(manifest: pd.DataFrame, column: str) -> list[str]:
    """Return, sorted, every Group whose Items hold more than one `column` value."""
    values_per_group = manifest.groupby("group")[column].nunique()
    return sorted(str(group) for group in values_per_group.index[values_per_group > 1])


def _embedding_measures(
    embeddings: np.ndarray | None, groups: list[str]
) -> dict[str, float | None]:
    """Return the effective sample size, its ICC and the diversity, or all None."""
    if embeddings is None:
        return dict.fromkeys(
            ("effective_sample_size", "intraclass_correlation", "diversity")
        )
    icc = intraclass_correlation(embeddings, groups)
    return {
        "effective_sample_size": effective_sample_size_from_icc(
            len(embeddings), len(set(groups)), icc
        ),
        "intraclass_correlation": icc,
        "diversity": vendi_score(embeddings),
    }


def _viability(
    counts: pd.Series, shares_per_set: dict[SetName, Fraction], minimum: int
) -> SplitViability:
    """Judge one Split Strategy from each label's expected examples per set."""
    expected = {
        set_name: {
            str(label): int(share * int(count)) for label, count in counts.items()
        }
        for set_name, share in shares_per_set.items()
    }
    return SplitViability(
        viable=all(
            count >= minimum
            for label_counts in expected.values()
            for count in label_counts.values()
        ),
        expected_examples_per_set=expected,
    )


def _examples_per_set(
    manifest: pd.DataFrame, unit: Unit, labels: list[str]
) -> dict[SetName, dict[str, int]]:
    """Count examples per label in each set present, zero where a label is absent."""
    examples = _examples(manifest, unit, ["set", "label"])
    table = pd.crosstab(examples["set"], examples["label"])
    return {
        set_name: {label: int(table.loc[set_name, label]) for label in labels}
        for set_name in SetName
        if set_name in table.index
    }


def _imbalanced(counts: pd.Series, tolerance: float) -> bool:
    """Whether any class's share is outside the even share by more than `tolerance`.

    Compared exactly, as fractions, so a share on the band's edge (such as
    55% of two classes at 10%) is never pushed out by float rounding.
    """
    total, classes = int(counts.sum()), len(counts)
    band = Fraction(str(tolerance))
    return any(
        abs(Fraction(int(count) * classes, total) - 1) > band for count in counts
    )


def _examples(manifest: pd.DataFrame, unit: Unit, columns: list[str]) -> pd.DataFrame:
    """Return one row per example in `unit`, keeping `columns`.

    In the Group unit a Group is one example within each distinct value of
    `columns`, so a Group in two sets counts once in each.
    """
    if unit is Unit.ITEM:
        return manifest[columns]
    return manifest[[*columns, "group"]].drop_duplicates()
