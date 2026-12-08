"""Import every ml_framework module, so a module that fails to import fails CI.

The modules are found by walking the package, so a new or renamed module gets a
case with no edit here. (The page-flip Project has its own copy for its package;
this one stays with the ML Framework when it moves to its own repo.)
"""

import importlib
import pkgutil

import pytest

import ml_framework

PACKAGE = ml_framework.__name__


def _skip_unimportable(_name: str) -> None:
    """Keep walking past a subpackage that fails to import; its own case reports it."""


MODULES = [
    PACKAGE,
    *(
        module.name
        for module in pkgutil.walk_packages(
            ml_framework.__path__, prefix=f"{PACKAGE}.", onerror=_skip_unimportable
        )
    ),
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports_from_package_root(module: str) -> None:
    """Import one module by its dotted name."""
    importlib.import_module(module)
