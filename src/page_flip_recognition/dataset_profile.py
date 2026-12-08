"""page-flip's part of the Dataset Profile: the provider's own split.

The provider's `training/` and `testing/` folders are page-flip's Waves. Their
split shares almost every Recording, so it leaks (ADR 0002); page-flip keeps
it as a variant to measure that leak. Drawing grouped Splits and naming a
Holdout belong to the ML Framework (ADR 0006, #6).
"""

import pandas as pd

# Each provider folder (Wave) and the set of the provider's split it becomes.
PROVIDER_SET_BY_WAVE = {"training": "training", "testing": "test"}


def with_provider_split(manifest: pd.DataFrame) -> pd.DataFrame:
    """Return `manifest` with a `set` column: the provider's split, by Wave."""
    return manifest.assign(set=manifest["wave"].map(PROVIDER_SET_BY_WAVE))
