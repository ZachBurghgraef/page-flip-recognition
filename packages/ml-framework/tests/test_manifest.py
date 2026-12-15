"""Hash a Manifest: the identity of a Source Dataset or Dataset Variant."""

import pandas as pd
import pytest

from ml_framework.manifest import (
    canonical_order,
    effective_groups,
    groups_with_several,
    leaking_groups,
    manifest_hash,
    manifest_schema,
)


def _small_manifest() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "wave": ["w2", "w1", "w1"],
            "file_hash": ["bb", "cc", "aa"],
            "group": ["g1", "g2", "g1"],
        }
    )


def test_manifest_hash_is_pinned_for_a_known_manifest() -> None:
    """The hash is stable across runs and machines.

    Expected: `sha256sum` over this canonical CSV, written by hand (columns
    sorted by name, Records sorted by every column, Unix newlines):

        file_hash,group,wave
        aa,g1,w1
        bb,g1,w2
        cc,g2,w1
    """
    assert manifest_hash(_small_manifest()) == (
        "3cfdebd61e32d3d9364728f8c72562e8b5140e49c9bd5f6ffebc7f0fc31bcf20"
    )


def test_manifest_hash_ignores_record_and_column_order() -> None:
    """Only content counts: shuffled Records or reordered columns hash the same."""
    manifest = _small_manifest()
    reordered = manifest.sample(frac=1, random_state=0)[["group", "wave", "file_hash"]]

    assert manifest_hash(reordered) == manifest_hash(manifest)


def _large_manifest(n_records: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "file_hash": [f"{i:064x}" for i in range(n_records)],
            "original_path": [f"w1/item_{i:09d}.jpg" for i in range(n_records)],
            "group": [f"g{i // 10}" for i in range(n_records)],
            "wave": "w1",
            "index": range(n_records),
        }
    )


@pytest.mark.parametrize(
    ("column", "new_value"),
    [
        ("file_hash", "f" * 64),
        ("original_path", "w2/item_999999999.jpg"),
        ("group", "g-other"),
        ("wave", "w2"),
        ("index", 999_999_999),
    ],
)
@pytest.mark.parametrize("record", [0, 5_000, 11_999])
def test_manifest_hash_changes_when_any_one_record_changes(
    record: int, column: str, new_value: object
) -> None:
    """Every field of every Record counts, past MLflow's 10,000-row digest limit."""
    manifest = _large_manifest(12_000)
    changed = manifest.copy()
    changed.loc[record, column] = new_value

    assert manifest_hash(changed) != manifest_hash(manifest)


def test_canonical_order_ignores_column_and_record_order() -> None:
    """Columns by name, then Records by every column."""
    manifest = _small_manifest()
    shuffled = manifest[["group", "wave", "file_hash"]].iloc[[2, 0, 1]]

    ordered = canonical_order(shuffled)

    assert list(ordered.columns) == ["file_hash", "group", "wave"]
    assert list(ordered["file_hash"]) == ["aa", "bb", "cc"]
    pd.testing.assert_frame_equal(ordered, canonical_order(manifest))


def test_an_item_with_no_declared_group_is_its_own_group() -> None:
    """A blank or missing `group` becomes `item:<file_hash>`."""
    manifest = pd.DataFrame(
        {"file_hash": ["aa", "bb", "cc", "dd"], "group": ["g1", None, " ", "g1"]}
    )

    assert list(effective_groups(manifest)) == ["g1", "item:bb", "item:cc", "g1"]
    assert list(effective_groups(manifest.drop(columns="group"))) == [
        "item:aa",
        "item:bb",
        "item:cc",
        "item:dd",
    ]


def test_leaking_groups_names_each_group_in_more_than_one_set() -> None:
    """An ungrouped Item is its own Group, so it never leaks."""
    split = pd.DataFrame(
        {
            "file_hash": ["aa", "bb", "cc", "dd", "ee"],
            "group": ["g1", "g1", "g2", "g2", None],
            "set": ["training", "test", "training", "training", "test"],
        }
    )

    assert leaking_groups(split) == ["g1"]
    assert leaking_groups(split[split["group"] != "g1"]) == []


def test_groups_with_several_checks_any_column() -> None:
    """The same check finds a Group that carries two labels."""
    manifest = pd.DataFrame(
        {
            "file_hash": ["aa", "bb", "cc", "dd"],
            "label": ["a", "b", "a", "a"],
            "group": ["g2", "g2", "g1", "g1"],
        }
    )

    assert groups_with_several(manifest, "label") == ["g2"]


def test_a_manifest_schema_marks_columns_with_missing_values_optional() -> None:
    """A blank Group is allowed; a column that is always filled is required."""
    manifest = pd.DataFrame(
        {
            "file_hash": ["aa", "bb"],
            "group": ["g1", None],
            "frame_index": [0, 1],
            "weight": [0.5, 1.0],
            "flipped": [True, False],
        }
    )

    columns = {c["name"]: c for c in manifest_schema(manifest).to_dict()}

    assert {name: c["type"] for name, c in columns.items()} == {
        "file_hash": "string",
        "group": "string",
        "frame_index": "long",
        "weight": "double",
        "flipped": "boolean",
    }
    assert {name for name, c in columns.items() if not c["required"]} == {"group"}
