"""The Dataset Profile: measurements and flags computed for a Dataset Variant.

A Manifest is profiled in a Unit: each example is one Item, or one whole Group.
The Manifest needs `label`, `group` and `set` columns; `set` holds the Split.
An Item with a blank `group` is its own Group, named by its `file_hash`.
"""

import enum
from fractions import Fraction
from typing import Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator

from ml_framework.diversity import (
    effective_sample_size_from_icc,
    intraclass_correlation,
    vendi_score,
)
from ml_framework.manifest import effective_groups


class Unit(enum.StrEnum):
    """What one example is: a single Item, or a whole Group."""

    ITEM = "item"
    GROUP = "group"


class SetName(enum.StrEnum):
    """The sets of a Split, in the order they are reported."""

    TRAINING = "training"
    VALIDATION = "validation"
    TEST = "test"


class SplitStrategy(BaseModel):
    """The shape of a Split: each set's share of the examples, chosen by a Project.

    The shares add up to 1. A set left out (such as the Validation set of a
    Training + Test Split) isn't judged.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    shares: dict[SetName, Fraction]

    @model_validator(mode="after")
    def _shares_add_up_to_one(self) -> Self:
        total = sum(self.shares.values(), Fraction(0))
        if total != 1:
            msg = f"{self.name}: shares add up to {total}, not 1"
            raise ValueError(msg)
        return self

    @classmethod
    def cross_validation(cls, name: str, *, test: Fraction, folds: int) -> Self:
        """Carve off `test` first, then split the rest into `folds` folds.

        Each fold's Validation part is the rest over `folds`; its Training part
        is the remaining `folds - 1` of them.
        """
        rest = 1 - test
        return cls(
            name=name,
            shares={
                SetName.TRAINING: rest * Fraction(folds - 1, folds),
                SetName.VALIDATION: rest / folds,
                SetName.TEST: test,
            },
        )


class StrategyFallback(BaseModel):
    """Two Split Strategies to compare: flag when only the fallback is viable."""

    model_config = ConfigDict(frozen=True)

    preferred: str
    fallback: str


class ProfilePolicy(BaseModel):
    """What a Project asks the Dataset Profile to judge, and by which thresholds.

    The variant is imbalanced when any class's share falls outside the even
    share (1 / number of classes) by more than `imbalance_tolerance` of that
    share; a share on the band's edge is inside it. A Split Strategy is viable
    when every label is expected to have at least `min_examples_per_set`
    examples in every set it names.
    """

    model_config = ConfigDict(frozen=True)

    split_strategies: tuple[SplitStrategy, ...] = ()
    imbalance_tolerance: float = 0.10
    min_examples_per_set: int = 30
    fallback: StrategyFallback | None = None

    @model_validator(mode="after")
    def _fallback_names_known_strategies(self) -> Self:
        if self.fallback is None:
            return self
        names = {strategy.name for strategy in self.split_strategies}
        unknown = sorted(
            {self.fallback.preferred, self.fallback.fallback} - names, key=str
        )
        if unknown:
            msg = f"The fallback names {unknown}, not among {sorted(names)}"
            raise ValueError(msg)
        return self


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
    policy: ProfilePolicy
    class_balance: dict[str, float]
    imbalanced: bool
    examples_per_set: dict[SetName, dict[str, int]]
    class_balance_per_set: dict[SetName, dict[str, float]]
    leaking: bool
    leaking_groups: list[str]
    split_viability: dict[str, SplitViability]
    needs_fallback_strategy: bool | None
    effective_sample_size: float | None
    intraclass_correlation: float | None
    diversity: float | None


def profile_dataset(
    manifest: pd.DataFrame,
    *,
    unit: Unit,
    policy: ProfilePolicy | None = None,
    embeddings: np.ndarray | None = None,
) -> DatasetProfile:
    """Return the Dataset Profile of `manifest`, counted in `unit`.

    `policy` names the Split Strategies to judge and the thresholds (see
    `ProfilePolicy`); without one, no Split Strategy is judged.
    `needs_fallback_strategy` is None unless the policy names a fallback.

    `embeddings`, one row per Record in Manifest order, give the effective
    sample size and the diversity (Vendi score). Both are over Items grouped by
    Group, whatever the Unit; without embeddings they are None.
    """
    policy = policy or ProfilePolicy()
    # An Item with no declared Group is its own Group.
    manifest = manifest.assign(group=effective_groups(manifest))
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
        strategy.name: _viability(counts, strategy, policy.min_examples_per_set)
        for strategy in policy.split_strategies
    }
    return DatasetProfile(
        unit=unit,
        policy=policy,
        class_balance={str(label): float(share) for label, share in shares.items()},
        imbalanced=_imbalanced(counts, policy.imbalance_tolerance),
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
        split_viability=viability,
        needs_fallback_strategy=(
            None
            if policy.fallback is None
            else viability[policy.fallback.fallback].viable
            and not viability[policy.fallback.preferred].viable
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
    counts: pd.Series, strategy: SplitStrategy, minimum: int
) -> SplitViability:
    """Judge one Split Strategy from each label's expected examples per set."""
    expected = {
        set_name: {
            str(label): int(share * int(count)) for label, count in counts.items()
        }
        for set_name, share in strategy.shares.items()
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
