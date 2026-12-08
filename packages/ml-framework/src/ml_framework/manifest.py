"""Hash a Manifest: the list of Records that defines a dataset (ADR 0001)."""

import hashlib

import pandas as pd


def manifest_hash(manifest: pd.DataFrame) -> str:
    """Return the sha256 of the Manifest's canonical form, as a hex string.

    The canonical form is the columns sorted by name, one Record per CSV line,
    Records sorted by every column, with Unix line endings. Column order, Record
    order and index therefore don't count; every field of every Record does.
    MLflow's digest field takes at most 36 characters, so truncate the result
    when logging it.
    """
    columns = sorted(manifest.columns)
    canonical = (
        manifest[columns].sort_values(columns).to_csv(index=False, lineterminator="\n")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
