import importlib
import pkgutil

import pytest

import page_flip_recognition


def _skip_unimportable(name):
    """Keep walking past a subpackage that fails to import; its own case reports the failure."""


MODULES = ["page_flip_recognition"] + [
    module.name
    for module in pkgutil.walk_packages(
        page_flip_recognition.__path__,
        prefix="page_flip_recognition.",
        onerror=_skip_unimportable,
    )
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports_from_package_root(module):
    importlib.import_module(module)
