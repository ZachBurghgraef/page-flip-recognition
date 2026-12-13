"""Manifests: the lists of Records that define datasets (ADR 0001).

A Record names its Item's `file_hash` and, where a Manifest has one, its
`group`. An Item with no declared Group is its own Group.
"""

import hashlib

import pandas as pd

# The Group an ungrouped Item stands in, before its file hash.
OWN_GROUP_PREFIX = "item:"


def canonical_order(manifest: pd.DataFrame) -> pd.DataFrame:
    """Return `manifest` with its columns sorted by name and Records by every column.

    Two Manifests holding the same Records, in any column or Record order,
    come out identical (index aside).
    """
    columns = sorted(manifest.columns)
    return manifest[columns].sort_values(columns, kind="stable")


def effective_groups(manifest: pd.DataFrame) -> pd.Series:
    """Return each Record's Group as text, aligned with `manifest`'s index.

    An Item with no declared Group (no `group` column, or a blank value) is
    its own Group: `item:<file_hash>`.
    """
    if "group" not in manifest.columns:
        return OWN_GROUP_PREFIX + manifest["file_hash"].astype(str)
    groups = manifest["group"].astype(object)
    blank = groups.isna() | (groups.astype(str).str.strip() == "")
    if not blank.any():
        return groups.astype(str)
    own = OWN_GROUP_PREFIX + manifest["file_hash"].astype(str)
    return groups.where(~blank, own).astype(str)


def groups_with_several(manifest: pd.DataFrame, column: str) -> list[str]:
    """Return, sorted, every Group whose Items hold more than one `column` value.

    Groups are `effective_groups`, so an ungrouped Item is its own Group.
    """
    values_per_group = (
        manifest.assign(group=effective_groups(manifest))
        .groupby("group")[column]
        .nunique()
    )
    return sorted(str(group) for group in values_per_group.index[values_per_group > 1])


def leaking_groups(manifest: pd.DataFrame) -> list[str]:
    """Return, sorted, every Group with Items in more than one set of the Split.

    The Split is `manifest`'s `set` column; a grouped Split returns none.
    """
    return groups_with_several(manifest, "set")


def manifest_hash(manifest: pd.DataFrame) -> str:
    """Return the sha256 of the Manifest's canonical form, as a hex string.

    The canonical form is `canonical_order`'s, one Record per CSV line, with
    Unix line endings. Column order, Record order and index therefore don't
    count; every field of every Record does. MLflow's digest field takes at
    most 36 characters, so truncate the result when logging it.
    """
    canonical = canonical_order(manifest).to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
