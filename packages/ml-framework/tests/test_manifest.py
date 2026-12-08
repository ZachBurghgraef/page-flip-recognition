"""Hash a Manifest: the identity of a Source Dataset or Dataset Variant."""

import pandas as pd
import pytest

from ml_framework.manifest import manifest_hash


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
