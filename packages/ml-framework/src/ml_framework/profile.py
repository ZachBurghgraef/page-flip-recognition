"""The Dataset Profile: measurements and flags computed for a Dataset Variant.

A Manifest is profiled in a Unit: each example is one Item, or one whole Group.
The Manifest needs `label`, `group` and `set` columns; `set` holds the Split.
"""

import enum
from fractions import Fraction

import pandas as pd
from pydantic import BaseModel, ConfigDict


class Unit(enum.StrEnum):
    """What one example is: a single Item, or a whole Group."""

    ITEM = "item"
    GROUP = "group"


# The sets of a Split, in the order they are reported.
SET_NAMES = ("training", "validation", "test")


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


def profile_dataset(
    manifest: pd.DataFrame,
    *,
    unit: Unit,
    imbalance_tolerance: float = 0.10,
) -> DatasetProfile:
    """Return the Dataset Profile of `manifest`, counted in `unit`.

    The variant is imbalanced when any class's share falls outside the even
    share (1 / number of classes) by more than `imbalance_tolerance` of that
    share; a share on the band's edge is inside it.
    """
    counts = _examples(manifest, unit, ["label"])["label"].value_counts()
    shares = counts / counts.sum()
    per_set = _examples_per_set(manifest, unit, sorted(counts.index))
    leaking_groups = _leaking_groups(manifest)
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
