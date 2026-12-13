"""What page-flip's tests share: one parameter per declared Experiment.

A test or fixture that takes `declaration_path` runs once per declaration file
under `experiments/`, read when tests are collected, so a new declaration is
tested with no test code of its own. It is a hook, not an importable constant,
so it works under every pytest import mode.
"""

import pytest

from page_flip_recognition import paths

DECLARATION_PATH = "declaration_path"


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize `declaration_path` with every file under `experiments/`.

    Module-scoped, so a module-scoped fixture that takes it runs once per
    declaration.
    """
    if DECLARATION_PATH in metafunc.fixturenames:
        metafunc.parametrize(
            DECLARATION_PATH,
            sorted((paths.REPO_ROOT / "experiments").glob("*.py")),
            ids=lambda path: path.stem,
            scope="module",
        )
