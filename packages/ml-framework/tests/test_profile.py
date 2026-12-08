"""The Dataset Profile: measurements and flags for a Dataset Variant (#5).

Every expected value here is worked out by hand from the synthetic Manifest the
test builds, never computed by the code under test.
"""

import pandas as pd
import pytest

from ml_framework.profile import Unit, profile_dataset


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
