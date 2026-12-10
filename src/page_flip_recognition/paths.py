"""Where page-flip keeps its outputs: the Project chooses, the ML Framework doesn't.

Paths are anchored at the repo root (two levels above this package in the src
layout), so they name the same folders from any working directory.
"""

import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUTPUTS = REPO_ROOT / "outputs"
ITEM_STORE_ROOT = OUTPUTS / "item-store"
PROJECT_NAME = "page-flip"
# The Project store (ADR 0003): mlflow.db, and each finalized Dataset Variant's
# Manifest under variants/.
PROJECT_STORE_ROOT = OUTPUTS / "projects" / PROJECT_NAME
