"""The Dataset Profile: measurements and flags computed for a Dataset Variant.

A Manifest is profiled in a Unit: each example is one Item, or one whole Group.
The Manifest needs `label`, `group` and `set` columns; `set` holds the Split.
"""

import enum
from collections.abc import Sequence
from fractions import Fraction

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict


class Unit(enum.StrEnum):
    """What one example is: a single Item, or a whole Group."""

    ITEM = "item"
    GROUP = "group"


# The sets of a Split, in the order they are reported.
SET_NAMES = ("training", "validation", "test")

# Each Split Strategy's share of the examples per set. Cross-validation takes a
# 20% Test set, then five folds over the rest: each fold's Validation part is
# a fifth of 80% and its Training part the other four fifths.
SPLIT_STRATEGIES: dict[str, dict[str, Fraction]] = {
    "70/10/20": {
        "training": Fraction(70, 100),
        "validation": Fraction(10, 100),
        "test": Fraction(20, 100),
    },
    "60/20/20": {
        "training": Fraction(60, 100),
        "validation": Fraction(20, 100),
        "test": Fraction(20, 100),
    },
    "cross-validation": {
        "training": Fraction(80, 100) * Fraction(4, 5),
        "validation": Fraction(80, 100) * Fraction(1, 5),
        "test": Fraction(20, 100),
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
    expected_examples_per_set: dict[str, dict[str, int]]


class DatasetProfile(BaseModel):
    """The measurements and flags for one Dataset Variant, in one Unit."""

    model_config = ConfigDict(frozen=True)

    unit: Unit
    class_balance: dict[str, float]
    imbalance_tolerance: float
    imbalanced: bool
    examples_per_set: dict[str, dict[str, int]]
    class_balance_per_set: dict[str, dict[str, float]]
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
    counts = _examples(manifest, unit, ["label"])["label"].value_counts()
    shares = counts / counts.sum()
    per_set = _examples_per_set(manifest, unit, sorted(counts.index))
    leaking_groups = _leaking_groups(manifest)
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
        effective_sample_size=(
            None
            if embeddings is None
            else effective_sample_size(embeddings, list(manifest["group"]))
        ),
        intraclass_correlation=(
            None
            if embeddings is None
            else intraclass_correlation(embeddings, list(manifest["group"]))
        ),
        diversity=None if embeddings is None else vendi_score(embeddings),
    )


def _check_shape(manifest: pd.DataFrame) -> None:
    """Refuse set names outside the Split, and Groups that carry two labels."""
    unknown_sets = sorted(set(manifest["set"]) - set(SET_NAMES))
    if unknown_sets:
        msg = f"Sets {unknown_sets} are not among {list(SET_NAMES)}"
        raise ManifestShapeError(msg)
    labels_per_group = manifest.groupby("group")["label"].nunique()
    mixed = sorted(str(group) for group in labels_per_group.index[labels_per_group > 1])
    if mixed:
        msg = f"Groups {mixed} carry more than one label"
        raise ManifestShapeError(msg)


def _viability(
    counts: pd.Series, shares_per_set: dict[str, Fraction], minimum: int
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
) -> dict[str, dict[str, int]]:
    """Count examples per label in each set present, zero where a label is absent."""
    examples = _examples(manifest, unit, ["set", "label"])
    table = pd.crosstab(examples["set"], examples["label"])
    return {
        set_name: {label: int(table.loc[set_name, label]) for label in labels}
        for set_name in SET_NAMES
        if set_name in table.index
    }


def _leaking_groups(manifest: pd.DataFrame) -> list[str]:
    """Return, sorted, every Group with Items in more than one set."""
    sets_per_group = manifest.groupby("group")["set"].nunique()
    return sorted(str(group) for group in sets_per_group.index[sets_per_group > 1])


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


def effective_sample_size(embeddings: np.ndarray, groups: Sequence[str]) -> float:
    """Return n / (1 + (m - 1) * ICC): how many independent Items these are worth.

    `groups` names each row's Group and m is the mean Group size. ICC is the
    one-way random-effects intraclass correlation, ICC(1), with the variance of
    every embedding dimension pooled (summed) and the estimate kept in [0, 1].
    """
    items = np.asarray(embeddings, dtype=float)
    icc = intraclass_correlation(items, groups)
    mean_group_size = len(items) / len(set(groups))
    return float(len(items) / (1 + (mean_group_size - 1) * icc))


def intraclass_correlation(embeddings: np.ndarray, groups: Sequence[str]) -> float:
    """Return ICC(1) of `embeddings` grouped by `groups`, kept in [0, 1].

    From one-way ANOVA over Groups of unequal size n_i: the between-Group
    variance is (MSB - MSW) / n0, with n0 = (n - sum(n_i^2) / n) / (G - 1), and
    ICC = between / (between + MSW). Squared distances are summed over the
    embedding dimensions. One Item per Group gives 0; no variance within any
    Group gives 1.
    """
    items = np.asarray(embeddings, dtype=float)
    _, group_of_item, sizes = np.unique(
        np.asarray(groups), return_inverse=True, return_counts=True
    )
    item_count, group_count = len(items), len(sizes)
    if group_count < 2:  # noqa: PLR2004 - between-Group variance needs two Groups
        msg = "The intraclass correlation needs at least two Groups"
        raise ValueError(msg)
    if group_count == item_count:
        return 0.0
    means = np.zeros((group_count, items.shape[1]))
    np.add.at(means, group_of_item, items)
    means /= sizes[:, None]
    between_squares = float(
        (sizes * ((means - items.mean(axis=0)) ** 2).sum(axis=1)).sum()
    )
    within_squares = float(((items - means[group_of_item]) ** 2).sum())
    between_mean_square = between_squares / (group_count - 1)
    within_mean_square = within_squares / (item_count - group_count)
    n0 = (item_count - float((sizes**2).sum()) / item_count) / (group_count - 1)
    between = max((between_mean_square - within_mean_square) / n0, 0.0)
    if between + within_mean_square == 0:
        return 1.0
    return between / (between + within_mean_square)


def vendi_score(embeddings: np.ndarray) -> float:
    """Return the Vendi score: the effective number of distinct Items.

    The exponential of the Shannon entropy of the eigenvalues of K / n, where K
    is the cosine-similarity matrix. It is 1 when every Item points the same
    way and n when all are orthogonal. The eigenvalues are taken from the
    d x d matrix X^T X / n, which shares K / n's non-zero ones.
    """
    items = np.asarray(embeddings, dtype=float)
    lengths = np.linalg.norm(items, axis=1, keepdims=True)
    if np.any(lengths == 0):
        msg = "An all-zero embedding has no direction"
        raise ValueError(msg)
    unit_items = items / lengths
    eigenvalues = np.linalg.eigvalsh(unit_items.T @ unit_items / len(items))
    eigenvalues = eigenvalues[eigenvalues > 0]
    return float(np.exp(-(eigenvalues * np.log(eigenvalues)).sum()))
