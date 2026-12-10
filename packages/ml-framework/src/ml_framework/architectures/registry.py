"""The registry of Architectures, by name, for Experiment declarations to choose from.

`@register_architecture` on an Architecture class adds it. A decorator runs only
when its module is imported, so `load_architectures(package)` first imports
every module of the ML Framework's Architectures and of a Project's `package`.
`unregistered_architectures(package)` finds any Architecture defined in a
package whose decorator was forgotten.
"""

import importlib
import inspect
import pkgutil
from types import ModuleType

from ml_framework.architectures.base import Architecture

ARCHITECTURES: dict[str, type[Architecture]] = {}


class DuplicateArchitectureError(ValueError):
    """Two different Architecture classes registered under one name."""


def register_architecture[A: type[Architecture]](cls: A) -> A:
    """Add an Architecture to the registry under its `name`, and return it.

    Raise TypeError if it lacks a required declaration, ValueError if its
    Search Space bounds a name it does not take (a typo, most likely), and
    DuplicateArchitectureError if another class already has that name.
    """
    for attribute in Architecture.required_declarations():
        if not hasattr(cls, attribute):
            msg = f"{cls.__qualname__} must declare `{attribute}` to be registered"
            raise TypeError(msg)
    unknown = set(cls.search_space) - cls.accepted_hyperparameters()
    if unknown:
        msg = (
            f"{cls.__qualname__}'s Search Space bounds {sorted(unknown)}, which are "
            f"neither its hyperparameters {sorted(cls.network_defaults())} nor "
            f"training keys {sorted(cls.training_keys)}"
        )
        raise ValueError(msg)
    existing = ARCHITECTURES.get(cls.name)
    if existing is not None and existing is not cls:
        msg = (
            f"Architecture name {cls.name!r} is taken by "
            f"{existing.__module__}.{existing.__qualname__}; "
            f"{cls.__module__}.{cls.__qualname__} needs another name"
        )
        raise DuplicateArchitectureError(msg)
    ARCHITECTURES[cls.name] = cls
    return cls


def _modules(package: ModuleType) -> list[ModuleType]:
    """Import and return the package and every module beneath it."""
    return [
        package,
        *(
            importlib.import_module(module.name)
            for module in pkgutil.walk_packages(
                package.__path__, prefix=f"{package.__name__}."
            )
        ),
    ]


def load_architectures(
    package: ModuleType | None = None,
) -> dict[str, type[Architecture]]:
    """Import every module of the ML Framework's Architectures and of `package`.

    A Project with Architectures of its own passes its package. Importing runs
    each module's `@register_architecture`, so an Architecture in a module
    nothing else imports is registered too, and the result does not depend on
    what was imported before. Return the registry, by name.
    """
    import ml_framework.architectures  # noqa: PLC0415 (this module's own package)

    _modules(ml_framework.architectures)
    if package is not None:
        _modules(package)
    return dict(ARCHITECTURES)


def unregistered_architectures(package: ModuleType) -> list[type[Architecture]]:
    """Return the concrete Architectures defined in `package` but not registered.

    A test that expects this to be empty catches a forgotten decorator.
    """
    modules = _modules(package)  # importing first runs every decorator
    registered = set(ARCHITECTURES.values())
    return [
        cls
        for module in modules
        for _, cls in inspect.getmembers(module, inspect.isclass)
        if issubclass(cls, Architecture)
        and cls.__module__ == module.__name__
        and not inspect.isabstract(cls)
        and cls not in registered
    ]
