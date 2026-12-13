"""What page-flip's tests share: its declarations and its fixture Source Dataset.

Plain constants, imported by the tests that need them (`from conftest import
...`), since `pytest.mark.parametrize` reads them when tests are collected.
"""

import pathlib

from page_flip_recognition import paths

# Every declaration file under `experiments/`: a new one is tested with no test
# code of its own.
EXPERIMENTS = sorted((paths.REPO_ROOT / "experiments").glob("*.py"))
# The committed fixture Source Dataset, in page-flip's layout
# (`fixtures/make_source_dataset.py` writes it).
FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "source_dataset"
