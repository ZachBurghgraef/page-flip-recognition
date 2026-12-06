"""Import every module of the package, so a module that fails to import fails CI.

The modules are found by walking the package, so a new or renamed module gets a
case with no edit here.
"""

import importlib
import pkgutil

import pytest

import page_flip_recognition

PACKAGE = page_flip_recognition.__name__


def _skip_unimportable(_name: str) -> None:
    """Keep walking past a subpackage that fails to import.

    Its own case reports the failure.
    """


MODULES = [
    PACKAGE,
    *(
        module.name
        for module in pkgutil.walk_packages(
            page_flip_recognition.__path__,
            prefix=f"{PACKAGE}.",
            onerror=_skip_unimportable,
        )
    ),
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports_from_package_root(module: str) -> None:
    """Import one module by its dotted name."""
    importlib.import_module(module)
