"""Drawing Splits: seeded, grouped, stratified, or by Holdout (ADR 0006)."""

from fractions import Fraction

import pandas as pd
import pytest

from ml_framework.manifest import leaking_groups
from ml_framework.profile import SetName, SplitStrategy
from ml_framework.splits import LeakingSplitError, SplitError, draw_folds, draw_split

SEVENTY_TEN_TWENTY = SplitStrategy(
    name="70/10/20",
    shares={
        SetName.TRAINING: Fraction(7, 10),
        SetName.VALIDATION: Fraction(1, 10),
        SetName.TEST: Fraction(2, 10),
    },
)
TRAINING_AND_TEST = SplitStrategy(
    name="80/20",
    shares={SetName.TRAINING: Fraction(4, 5), SetName.TEST: Fraction(1, 5)},
)


def _manifest(groups: int = 60, items_per_group: int = 4) -> pd.DataFrame:
    """Return `groups` Groups g000.. of `items_per_group` Items; even ones are a.

    Each Group's first Item is in Wave `late`, the rest in Wave `early`, so a
    Holdout of `late` splits every Group.
    """
    return pd.DataFrame(
        [
            {
                "file_hash": f"{g:03d}{i:061d}",
                "label": "a" if g % 2 == 0 else "b",
                "group": f"g{g:03d}",
                "wave": "late" if i == 0 else "early",
            }
            for g in range(groups)
            for i in range(items_per_group)
        ]
    )


def _sets_by_hash(split: pd.DataFrame) -> dict[str, str]:
    return dict(zip(split["file_hash"], split["set"], strict=True))


def test_a_default_split_keeps_every_group_in_one_set() -> None:
    """With no Holdout the Split is grouped, so it never leaks."""
    split = draw_split(_manifest(), strategy=SEVENTY_TEN_TWENTY, seed=0)

    assert leaking_groups(split) == []
    assert set(split["set"]) == {"training", "validation", "test"}


def test_the_test_set_takes_its_share_of_groups_stratified_by_label() -> None:
    """60 Groups, 30 per label: 20% is 12 Groups, 6 of each label."""
    split = draw_split(_manifest(), strategy=SEVENTY_TEN_TWENTY, seed=0)

    test = split[split["set"] == "test"]
    assert test["group"].nunique() == 60 // 5
    assert test.groupby("label")["group"].nunique().to_dict() == {"a": 6, "b": 6}


def test_the_validation_set_comes_from_the_rest_in_proportion() -> None:
    """70/10 of the remaining 48 Groups: one eighth, 6 Groups."""
    split = draw_split(_manifest(), strategy=SEVENTY_TEN_TWENTY, seed=0)

    assert split[split["set"] == "validation"]["group"].nunique() == 48 // 8


def test_a_strategy_without_validation_gives_no_validation_set() -> None:
    """Training + Test: every Item outside the Test set is in Training."""
    split = draw_split(_manifest(), strategy=TRAINING_AND_TEST, seed=0)

    assert set(split["set"]) == {"training", "test"}


def test_the_same_manifest_and_seed_give_the_same_split() -> None:
    """Reproducibility is the guarantee (ADR 0006)."""
    first = draw_split(_manifest(), strategy=SEVENTY_TEN_TWENTY, seed=7)
    again = draw_split(_manifest(), strategy=SEVENTY_TEN_TWENTY, seed=7)

    assert _sets_by_hash(first) == _sets_by_hash(again)


def test_record_order_does_not_change_the_split() -> None:
    """The Manifest's hash ignores Record order, so the Split must too."""
    manifest = _manifest()
    shuffled = manifest.sample(frac=1, random_state=3)

    first = draw_split(manifest, strategy=SEVENTY_TEN_TWENTY, seed=7)
    again = draw_split(shuffled, strategy=SEVENTY_TEN_TWENTY, seed=7)

    assert _sets_by_hash(first) == _sets_by_hash(again)
    assert list(again.index) == list(shuffled.index)


def test_a_different_seed_gives_a_different_split() -> None:
    """The seed is what varies a Split of one Manifest."""
    first = draw_split(_manifest(), strategy=SEVENTY_TEN_TWENTY, seed=0)
    other = draw_split(_manifest(), strategy=SEVENTY_TEN_TWENTY, seed=1)

    assert _sets_by_hash(first) != _sets_by_hash(other)


def test_a_holdout_puts_exactly_the_named_waves_items_in_the_test_set() -> None:
    """Every `late` Item is in the Test set, and nothing else is."""
    manifest = _manifest()

    split = draw_split(
        manifest,
        strategy=SEVENTY_TEN_TWENTY,
        seed=0,
        holdout=["late"],
        allow_leaking=True,
    )

    test = split["set"] == "test"
    assert (test == (manifest["wave"] == "late")).all()


def test_a_leaking_split_is_refused_unless_allowed() -> None:
    """A Holdout of `late` splits all 60 Groups."""
    with pytest.raises(LeakingSplitError, match="60 Groups"):
        draw_split(_manifest(), strategy=SEVENTY_TEN_TWENTY, seed=0, holdout=["late"])


def test_an_allowed_leaking_split_names_its_leaking_groups() -> None:
    """Leaking is allowed here, and every split Group is reported."""
    split = draw_split(
        _manifest(groups=10),
        strategy=TRAINING_AND_TEST,
        seed=0,
        holdout=["late"],
        allow_leaking=True,
    )

    assert leaking_groups(split) == [f"g{g:03d}" for g in range(10)]


def test_a_holdout_that_keeps_groups_whole_does_not_leak() -> None:
    """Ten whole Groups in `late`; Validation still comes from the rest."""
    manifest = _manifest()
    late_groups = {f"g{g:03d}" for g in range(10)}
    manifest["wave"] = manifest["group"].map(
        lambda g: "late" if g in late_groups else "early"
    )

    split = draw_split(manifest, strategy=SEVENTY_TEN_TWENTY, seed=0, holdout=["late"])

    assert leaking_groups(split) == []
    assert split[split["set"] == "test"]["group"].nunique() == len(late_groups)
    assert split[split["set"] == "validation"]["group"].nunique() > 0


def test_a_holdout_of_an_unknown_wave_is_refused() -> None:
    """A misspelled Wave would otherwise give an empty Test set."""
    with pytest.raises(SplitError, match="missing"):
        draw_split(
            _manifest(), strategy=SEVENTY_TEN_TWENTY, seed=0, holdout=["missing"]
        )


def test_too_few_groups_for_a_share_is_refused() -> None:
    """A Test share of 1/5 needs five Groups."""
    with pytest.raises(SplitError, match="at least 5 Groups"):
        draw_split(_manifest(groups=4), strategy=TRAINING_AND_TEST, seed=0)


def test_an_item_with_no_group_is_its_own_group() -> None:
    """Ungrouped Items spread over sets one by one."""
    manifest = _manifest(groups=1, items_per_group=40)
    manifest["group"] = None
    manifest["label"] = ["a", "b"] * 20

    split = draw_split(manifest, strategy=TRAINING_AND_TEST, seed=0)

    assert (split["set"] == "test").sum() == 40 // 5
    assert leaking_groups(split) == []


@pytest.mark.parametrize("k", [2, 3, 5])
def test_folds_never_share_a_group(k: int) -> None:
    """Every Record of a Group is in one fold, and every fold is used."""
    manifest = _manifest()

    folds = draw_folds(manifest, k=k, seed=0)

    assert folds.index.equals(manifest.index)
    assert sorted(folds.unique()) == list(range(k))
    assert manifest.assign(fold=folds).groupby("group")["fold"].nunique().max() == 1


@pytest.mark.parametrize("k", [3, 5])
def test_each_fold_keeps_the_label_ratio(k: int) -> None:
    """Imbalanced 1:2 labels: each fold's share of `a` is within 5 points of 1/3."""
    manifest = _manifest(groups=60).assign(
        label=lambda m: ["a" if int(g[1:]) % 3 == 0 else "b" for g in m["group"]]
    )

    folds = draw_folds(manifest, k=k, seed=0)

    share_of_a = (manifest["label"] == "a").groupby(folds).mean()
    assert share_of_a.sub(1 / 3).abs().max() <= 0.05  # noqa: PLR2004
    sizes = folds.value_counts()
    assert sizes.max() - sizes.min() <= 2 * 4  # within two Groups of four Items


def test_folds_are_the_same_in_any_record_order_and_change_with_the_seed() -> None:
    """Reproducible from the Records and seed alone, as a Split is."""
    manifest = _manifest()
    shuffled = manifest.sample(frac=1, random_state=1)

    folds = draw_folds(manifest, k=5, seed=0)
    again = draw_folds(shuffled, k=5, seed=0)
    reseeded = draw_folds(manifest, k=5, seed=1)

    by_hash = dict(zip(manifest["file_hash"], folds, strict=True))
    assert dict(zip(shuffled["file_hash"], again, strict=True)) == by_hash
    assert not reseeded.equals(folds)


def test_an_item_without_a_group_is_its_own_group_in_the_folds() -> None:
    """Blank Groups don't pool together: 20 ungrouped Items fill 5 folds."""
    manifest = _manifest(groups=20, items_per_group=1).assign(group="")

    folds = draw_folds(manifest, k=5, seed=0)

    assert folds.value_counts().to_dict() == dict.fromkeys(range(5), 4)


@pytest.mark.parametrize(("k", "match"), [(1, "at least 2 folds"), (7, "there are 6")])
def test_folds_need_two_and_no_more_than_the_groups(k: int, match: str) -> None:
    """Six Groups can't make seven folds, and one fold doesn't cross-validate."""
    with pytest.raises(SplitError, match=match):
        draw_folds(_manifest(groups=6), k=k, seed=0)
