"""Where page-flip keeps its outputs: the Project chooses, the ML Framework doesn't.

Paths are anchored at the repo root (two levels above this package in the src
layout), so they name the same folders from any working directory.
"""

import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUTPUTS = REPO_ROOT / "outputs"
ITEM_STORE_ROOT = OUTPUTS / "item-store"
