"""The Dataset Profile: measurements and flags for a Dataset Variant (#5).

Every expected value here is worked out by hand from the synthetic Manifest the
test builds, never computed by the code under test.
"""

import numpy as np
import pandas as pd
import pytest

from ml_framework.profile import (
    DatasetProfile,
    ManifestShapeError,
    Unit,
    profile_dataset,
)


def _manifest(counts: dict[tuple[str, str, str], int]) -> pd.DataFrame:
    """Build a Manifest with `count` Items for each (label, group, set)."""
    records = [
        {"label": label, "group": group, "set": set_name}
        for (label, group, set_name), count in counts.items()
        for _ in range(count)
    ]
    return pd.DataFrame(records)


def _one_group_per_item(label_counts: dict[str, int], set_name: str) -> pd.DataFrame:
    """Build a Manifest whose Items are each their own Group, all in one set."""
    return _manifest(
        {
            (label, f"{label}-{index}", set_name): 1
            for label, count in label_counts.items()
            for index in range(count)
        }
    )


def test_class_balance_is_each_labels_share_of_the_items() -> None:
    """Three of four Items are `a`: 75% and 25%."""
    manifest = _one_group_per_item({"a": 3, "b": 1}, "training")

    profile = profile_dataset(manifest, unit=Unit.ITEM)

    assert profile.class_balance == {"a": 0.75, "b": 0.25}


def test_in_the_group_unit_each_group_counts_once() -> None:
    """One Group of six `a` Items against three one-Item `b` Groups: 25% `a`."""
    manifest = _manifest(
        {
            ("a", "a-0", "training"): 6,
            ("b", "b-0", "training"): 1,
            ("b", "b-1", "training"): 1,
            ("b", "b-2", "training"): 1,
        }
    )

    profile = profile_dataset(manifest, unit=Unit.GROUP)

    assert profile.class_balance == {"a": 0.25, "b": 0.75}


TEN_LABELS = [f"label-{index}" for index in range(10)]


@pytest.mark.parametrize(
    ("label_counts", "imbalanced"),
    [
        # Two classes: the even share is 50%, the band 45-55%.
        ({"a": 55, "b": 45}, False),
        ({"a": 56, "b": 44}, True),
        # Ten classes: the even share is 10%, the band 9-11%.
        (dict(zip(TEN_LABELS, [11, 9, *[10] * 8], strict=True)), False),
        (dict(zip(TEN_LABELS, [12, 8, *[10] * 8], strict=True)), True),
    ],
)
def test_imbalance_is_flagged_outside_ten_percent_of_the_even_share(
    label_counts: dict[str, int], *, imbalanced: bool
) -> None:
    """The band is the even share plus or minus 10% of it, edges included."""
    manifest = _one_group_per_item(label_counts, "training")

    profile = profile_dataset(manifest, unit=Unit.ITEM)

    assert profile.imbalanced is imbalanced


def test_the_imbalance_tolerance_is_configurable() -> None:
    """At 20% the two-class band is 40-60%, so 56% no longer counts."""
    manifest = _one_group_per_item({"a": 56, "b": 44}, "training")

    profile = profile_dataset(manifest, unit=Unit.ITEM, imbalance_tolerance=0.2)

    assert profile.imbalanced is False


# Group `a-0` has Items in both the Training and Test sets, so this Split leaks.
LEAKING = {
    ("a", "a-0", "training"): 3,
    ("a", "a-0", "test"): 1,
    ("b", "b-0", "training"): 2,
    ("b", "b-1", "validation"): 1,
}


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        (
            Unit.ITEM,
            {
                "training": {"a": 3, "b": 2},
                "validation": {"a": 0, "b": 1},
                "test": {"a": 1, "b": 0},
            },
        ),
        (
            Unit.GROUP,
            {
                "training": {"a": 1, "b": 1},
                "validation": {"a": 0, "b": 1},
                "test": {"a": 1, "b": 0},
            },
        ),
    ],
)
def test_examples_per_label_per_set_are_counted_in_the_unit(
    unit: Unit, expected: dict[str, dict[str, int]]
) -> None:
    """A label missing from a set counts zero; a leaking Group counts in each set."""
    profile = profile_dataset(_manifest(LEAKING), unit=unit)

    assert profile.examples_per_set == expected


def test_class_balance_is_reported_for_each_set() -> None:
    """Training holds three `a` Items and two `b`: 60% and 40%."""
    profile = profile_dataset(_manifest(LEAKING), unit=Unit.ITEM)

    assert profile.class_balance_per_set == {
        "training": {"a": 0.6, "b": 0.4},
        "validation": {"a": 0.0, "b": 1.0},
        "test": {"a": 1.0, "b": 0.0},
    }


def test_a_group_in_more_than_one_set_raises_the_leakage_flag() -> None:
    """`a-0` is in Training and Test."""
    profile = profile_dataset(_manifest(LEAKING), unit=Unit.ITEM)

    assert profile.leaking is True
    assert profile.leaking_groups == ["a-0"]


def test_a_grouped_split_clears_the_leakage_flag() -> None:
    """Every Group stays within one set."""
    manifest = _manifest(
        {
            ("a", "a-0", "training"): 3,
            ("a", "a-1", "test"): 1,
            ("b", "b-0", "training"): 2,
        }
    )

    profile = profile_dataset(manifest, unit=Unit.ITEM)

    assert profile.leaking is False
    assert profile.leaking_groups == []


# Viability is worked from expected counts: floor(share of the set x examples of
# the label), against 30 per label per set. Cross-validation takes a 20% Test
# set, then five folds over the rest, so each fold's Validation part is 16% and
# its Training part 64%.
@pytest.mark.parametrize(
    ("label_counts", "viable"),
    [
        # 300: 70/10/20 Validation 30; cross-validation Validation 48, Test 60.
        ({"a": 300, "b": 300}, {"70/10/20": True, "60/20/20": True, "cv": True}),
        # 299: 70/10/20 Validation 29; 60/20/20 Validation and Test 59;
        # cross-validation Validation 47, Test 59.
        ({"a": 299, "b": 299}, {"70/10/20": False, "60/20/20": True, "cv": True}),
        # 150: 60/20/20 Validation 30; cross-validation Validation 24.
        ({"a": 150, "b": 150}, {"70/10/20": False, "60/20/20": True, "cv": False}),
        # 149: 60/20/20 Validation and Test 29.
        ({"a": 149, "b": 149}, {"70/10/20": False, "60/20/20": False, "cv": False}),
        # Every label must reach 30: `b` alone holds the others back.
        ({"a": 1000, "b": 149}, {"70/10/20": False, "60/20/20": False, "cv": False}),
    ],
)
def test_a_split_strategy_is_viable_when_every_label_reaches_30_in_every_set(
    label_counts: dict[str, int], viable: dict[str, bool]
) -> None:
    """Each Split Strategy is reported; none is chosen."""
    manifest = _one_group_per_item(label_counts, "training")

    profile = profile_dataset(manifest, unit=Unit.ITEM)

    assert {
        strategy: profile.split_viability[strategy].viable
        for strategy in ("70/10/20", "60/20/20", "cross-validation")
    } == {
        "70/10/20": viable["70/10/20"],
        "60/20/20": viable["60/20/20"],
        "cross-validation": viable["cv"],
    }


def test_viability_is_counted_in_the_unit() -> None:
    """300 Items per label, but only 150 Groups of two: 70/10/20 isn't viable."""
    manifest = _manifest(
        {
            (label, f"{label}-{index}", "training"): 2
            for label in ("a", "b")
            for index in range(150)
        }
    )

    assert profile_dataset(manifest, unit=Unit.ITEM).split_viability["70/10/20"].viable
    assert (
        not profile_dataset(manifest, unit=Unit.GROUP)
        .split_viability["70/10/20"]
        .viable
    )


def test_the_minimum_examples_per_set_is_configurable() -> None:
    """At 24, 150 per label make cross-validation viable (Validation 24)."""
    manifest = _one_group_per_item({"a": 150, "b": 150}, "training")

    profile = profile_dataset(manifest, unit=Unit.ITEM, min_examples_per_set=24)

    assert profile.split_viability["cross-validation"].viable


@pytest.mark.parametrize(
    ("per_label", "flagged"),
    [(299, True), (150, True), (300, False), (149, False)],
)
def test_60_20_20_viable_but_70_10_20_not_is_flagged(
    per_label: int, *, flagged: bool
) -> None:
    """Flagged only when 60/20/20 is viable and 70/10/20 isn't."""
    manifest = _one_group_per_item({"a": per_label, "b": per_label}, "training")

    profile = profile_dataset(manifest, unit=Unit.ITEM)

    assert profile.viable_at_60_20_20_not_70_10_20 is flagged


def test_embeddings_give_the_effective_sample_size_and_diversity() -> None:
    """Two Groups of two identical Items, the Groups orthogonal.

    ICC is 1, so the effective size is the number of Groups, 2. The cosine
    kernel over n = 4 has eigenvalues 1/2 and 1/2, so the Vendi score is 2.
    """
    manifest = _manifest({("a", "g", "training"): 2, ("b", "h", "test"): 2})
    embeddings = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])

    profile = profile_dataset(manifest, unit=Unit.ITEM, embeddings=embeddings)

    assert profile.effective_sample_size == pytest.approx(2.0)
    assert profile.intraclass_correlation == pytest.approx(1.0)
    assert profile.diversity == pytest.approx(2.0)


def test_without_embeddings_the_embedding_measures_are_absent() -> None:
    """They are None, not zero, so they can't be mistaken for a measurement."""
    profile = profile_dataset(_manifest(LEAKING), unit=Unit.ITEM)

    assert profile.effective_sample_size is None
    assert profile.intraclass_correlation is None
    assert profile.diversity is None


def test_embeddings_must_have_one_row_per_item() -> None:
    """A mismatch would pair Items with the wrong embeddings."""
    with pytest.raises(ManifestShapeError, match="4 embeddings for 7 Items"):
        profile_dataset(_manifest(LEAKING), unit=Unit.ITEM, embeddings=np.ones((4, 2)))


def test_non_string_labels_are_keyed_by_their_text_everywhere() -> None:
    """Labels 0 and 1: every per-label mapping uses "0" and "1", so they line up."""
    manifest = _manifest(
        {
            (0, "g-0", "training"): 3,
            (1, "g-1", "training"): 1,
            (1, "g-2", "test"): 1,
        }
    )

    profile = profile_dataset(manifest, unit=Unit.ITEM)

    assert profile.class_balance == {"0": 0.6, "1": 0.4}
    assert profile.examples_per_set == {
        "training": {"0": 3, "1": 1},
        "test": {"0": 0, "1": 1},
    }
    assert profile.class_balance_per_set == {
        "training": {"0": 0.75, "1": 0.25},
        "test": {"0": 0.0, "1": 1.0},
    }


def test_the_profile_round_trips_through_json() -> None:
    """The profile is stored with its variant as JSON and reads back unchanged."""
    profile = profile_dataset(_manifest(LEAKING), unit=Unit.GROUP)

    assert DatasetProfile.model_validate_json(profile.model_dump_json()) == profile


def test_a_set_name_outside_the_split_is_refused() -> None:
    """`val` would otherwise be counted as a fourth set."""
    manifest = _manifest({("a", "a-0", "training"): 1, ("b", "b-0", "val"): 1})

    with pytest.raises(ManifestShapeError, match="val"):
        profile_dataset(manifest, unit=Unit.ITEM)


def test_a_group_with_two_labels_is_refused() -> None:
    """In the Group unit it would count once per label."""
    manifest = _manifest({("a", "g-0", "training"): 1, ("b", "g-0", "training"): 1})

    with pytest.raises(ManifestShapeError, match="g-0"):
        profile_dataset(manifest, unit=Unit.GROUP)
