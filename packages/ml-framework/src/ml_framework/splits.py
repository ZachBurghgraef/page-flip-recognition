"""Draw a Split: seeded, stratified by label and grouped by Group (ADR 0006).

With no Holdout, the Test set is carved off first by scikit-learn's
`StratifiedGroupKFold` over every Item; the Validation set, if the Split
Strategy names one, is drawn the same way from what remains. With a Holdout,
the Test set is exactly the Items of the named Waves and the Validation set is
drawn from the other Waves.

`draw_folds` divides Records into the k folds of cross-validation the same
way: seeded, stratified by label, and grouped by Group, so no Group is in two
folds.

What is guaranteed is reproducibility: the same Manifest (in any Record order)
and seed give the same Split, and the same folds. A Split that puts one Group
in two sets leaks; it is refused unless the caller allows it.

The Manifest needs `file_hash`, `label` and `group` columns, and `wave` when a
Holdout is named. An Item with no Group (a blank `group`) is its own Group.
"""

from collections.abc import Collection
from fractions import Fraction

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ml_framework.manifest import canonical_order, effective_groups
from ml_framework.profile import SetName, SplitStrategy


class LeakingSplitError(ValueError):
    """The Split puts a Group in more than one set, and leaking wasn't allowed."""


class SplitError(ValueError):
    """The Split can't be drawn: an unknown Wave, or too few Groups for a share."""


def draw_split(
    manifest: pd.DataFrame,
    *,
    strategy: SplitStrategy,
    seed: int,
    holdout: Collection[str] | None = None,
    allow_leaking: bool = False,
) -> pd.DataFrame:
    """Return `manifest` with a `set` column holding the Split, Records in order.

    Without `holdout`, the Test set takes `strategy`'s Test share of the Items,
    drawn by Group. With `holdout`, the Test set is the Items of those Waves and
    any Test share is unused (`VariantSpec` refuses one, so a Dataset Variant
    never carries a share it ignores). Either way the Validation set takes its share of
    what remains, in proportion to the Training share; a Strategy with no
    Validation share gives no Validation set.

    A share p/q is drawn as p of q stratified, grouped folds, so it needs at
    least q Groups. Raise `SplitError` if there are too few, or if `holdout`
    names a Wave the Manifest doesn't hold. Raise `LeakingSplitError` if the
    Split puts a Group in more than one set (only a Holdout can) and
    `allow_leaking` is False.
    """
    # Positions, not the caller's index, so a repeated index label can't clash.
    ordered = canonical_order(manifest.reset_index(drop=True))
    groups = effective_groups(ordered)
    labels = ordered["label"].astype(str)
    sets = pd.Series(SetName.TRAINING.value, index=ordered.index, dtype=object)

    if holdout is None:
        test = _draw(labels, groups, strategy.shares.get(SetName.TEST, 0), seed)
    else:
        unknown = sorted(set(holdout) - set(ordered["wave"].astype(str)))
        if unknown:
            msg = f"The Holdout names Waves {unknown}, which hold no Items"
            raise SplitError(msg)
        test = ordered["wave"].astype(str).isin(set(holdout)).to_numpy()
    sets[test] = SetName.TEST.value

    validation_share = _share_of_rest(strategy)
    rest = ~test
    validation = _draw(labels[rest], groups[rest], validation_share, seed)
    sets[ordered.index[rest][validation]] = SetName.VALIDATION.value

    split = manifest.assign(set=sets.sort_index().to_numpy())
    leaking = leaking_groups(split)
    if leaking and not allow_leaking:
        msg = (
            f"The Split puts {len(leaking)} Groups in more than one set "
            f"(such as {leaking[:3]}); allow a leaking Split to build it anyway"
        )
        raise LeakingSplitError(msg)
    return split


def draw_folds(manifest: pd.DataFrame, *, k: int, seed: int) -> pd.Series:
    """Return the fold, 0 to k-1, of each Record of `manifest`, aligned with its index.

    The folds are scikit-learn's `StratifiedGroupKFold`, shuffled with `seed`:
    each holds about 1/k of the Records with about the label ratio of the
    whole, and every Record of a Group is in the same fold. The same Records,
    in any order, and seed give the same folds. Raise `SplitError` if there
    are fewer than `k` Groups, or `k` is below 2.
    """
    if k < 2:  # noqa: PLR2004 - two folds are the fewest that cross-validate
        msg = f"Cross-validation needs at least 2 folds; k={k} is declared"
        raise SplitError(msg)
    ordered = canonical_order(manifest.reset_index(drop=True))
    groups = effective_groups(ordered)
    if groups.nunique() < k:
        msg = (
            f"{k} folds need at least {k} Groups to draw from; "
            f"there are {groups.nunique()}"
        )
        raise SplitError(msg)
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    labels = ordered["label"].astype(str)
    folds = np.zeros(len(ordered), dtype=int)
    for fold, (_, members) in enumerate(
        splitter.split(np.zeros(len(ordered)), labels, groups)
    ):
        folds[members] = fold
    by_position = pd.Series(folds, index=ordered.index).sort_index()
    return pd.Series(by_position.to_numpy(), index=manifest.index, name="fold")


def leaking_groups(split: pd.DataFrame) -> list[str]:
    """Return, sorted, every Group with Items in more than one set of `split`."""
    sets_per_group = split.assign(group=effective_groups(split)).groupby("group")["set"]
    counts = sets_per_group.nunique()
    return sorted(str(group) for group in counts.index[counts > 1])


def _share_of_rest(strategy: SplitStrategy) -> Fraction:
    """Return the Validation set's share of the Training and Validation sets."""
    validation = strategy.shares.get(SetName.VALIDATION, Fraction(0))
    rest = strategy.shares.get(SetName.TRAINING, Fraction(0)) + validation
    return Fraction(0) if rest == 0 else validation / rest


def _draw(
    labels: pd.Series, groups: pd.Series, share: Fraction, seed: int
) -> np.ndarray:
    """Return a mask picking `share` of the Records, by Group, stratified by label.

    The share p/q is p of q `StratifiedGroupKFold` folds, shuffled with `seed`.
    """
    share = Fraction(share)
    picked = np.zeros(len(labels), dtype=bool)
    if share == 0 or len(labels) == 0:
        return picked
    if share == 1:
        return ~picked
    folds = share.denominator
    group_count = groups.nunique()
    if group_count < folds:
        msg = (
            f"A share of {share} needs at least {folds} Groups to draw from; "
            f"there are {group_count}"
        )
        raise SplitError(msg)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_tests = splitter.split(np.zeros(len(labels)), labels, groups)
    for _, fold_test in list(fold_tests)[: share.numerator]:
        picked[fold_test] = True
    return picked
