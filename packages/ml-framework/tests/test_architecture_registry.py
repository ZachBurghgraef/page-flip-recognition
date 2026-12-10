"""Architectures register by name; the loader finds them by walking a package."""

import importlib
import pathlib
import sys
import textwrap

import pytest
from torch import nn

import ml_framework.architectures
from ml_framework.architectures import (
    Architecture,
    Choice,
    DuplicateArchitectureError,
    SearchSpace,
    load_architectures,
    register_architecture,
    registry,
    unregistered_architectures,
)
from ml_framework.architectures.baseline_cnn import BaselineCNN
from ml_framework.pipelines import ImageShape
from ml_framework.profile import Unit

FAKE_PACKAGE = "fake_architectures"

# One small Architecture, written into a fake package's modules.
TINY = """
from torch import nn

from ml_framework.architectures import (
    Architecture, Choice, SearchSpace, register_architecture,
)
from ml_framework.profile import Unit


{decorator}
class {cls}(Architecture):
    name = "{name}"
    unit = Unit.ITEM
    search_space = SearchSpace(width=Choice([2]))

    def build_network(self, input_shape, width=2):
        size = input_shape.height * input_shape.width * int(input_shape.channels)
        return nn.Sequential(nn.Flatten(), nn.Linear(size, width), nn.Linear(width, 1))
"""


def _tiny(cls: str, name: str, *, registered: bool = True) -> str:
    decorator = "@register_architecture" if registered else ""
    return TINY.format(cls=cls, name=name, decorator=decorator)


@pytest.fixture
def empty_registry(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Swap in an empty registry for the test, so it registers nothing for good."""
    fresh: dict = {}
    monkeypatch.setattr(registry, "ARCHITECTURES", fresh)
    return fresh


@pytest.fixture
def write_fake_package(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> object:
    """Return a function that writes a fake package, given as {module path: source}."""
    monkeypatch.syspath_prepend(str(tmp_path))
    yield lambda files: [
        _write(tmp_path / FAKE_PACKAGE / path, source) for path, source in files.items()
    ]
    for name in list(sys.modules):
        if name == FAKE_PACKAGE or name.startswith(f"{FAKE_PACKAGE}."):
            del sys.modules[name]


def _write(path: pathlib.Path, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source))


def _tiny_class(name: str) -> type[Architecture]:
    class Tiny(Architecture):
        unit = Unit.ITEM
        search_space = SearchSpace(width=Choice([2]))

        def build_network(self, input_shape: ImageShape, width: int = 2) -> nn.Module:
            size = input_shape.height * input_shape.width
            return nn.Sequential(nn.Flatten(), nn.Linear(size, width))

    Tiny.name = name
    return Tiny


def test_a_registered_architecture_is_found_by_its_name(empty_registry: dict) -> None:
    """The decorator returns the class unchanged and files it under its name."""
    tiny = _tiny_class("tiny")

    assert register_architecture(tiny) is tiny
    assert empty_registry == {"tiny": tiny}


@pytest.mark.usefixtures("empty_registry")
def test_a_second_class_under_a_taken_name_is_refused() -> None:
    """Two classes named alike raise, naming the class that holds the name."""
    register_architecture(_tiny_class("tiny"))

    with pytest.raises(DuplicateArchitectureError, match="'tiny' is taken by"):
        register_architecture(_tiny_class("tiny"))


def test_registering_the_same_class_twice_is_harmless(empty_registry: dict) -> None:
    """Re-running a decorator on one class, as a module reload does, is not a clash."""
    tiny = _tiny_class("tiny")
    register_architecture(tiny)
    register_architecture(tiny)

    assert empty_registry == {"tiny": tiny}


@pytest.mark.usefixtures("empty_registry")
def test_a_class_without_a_search_space_cannot_register() -> None:
    """Each of name, Unit and Search Space must be declared to register."""
    tiny = _tiny_class("tiny")
    del tiny.search_space

    with pytest.raises(TypeError, match="search_space"):
        register_architecture(tiny)


@pytest.mark.usefixtures("empty_registry")
def test_the_loader_registers_modules_nothing_imported(
    write_fake_package: object,
) -> None:
    """Architectures in modules and subpackages register once the loader walks them."""
    write_fake_package(  # type: ignore[operator]
        {
            "__init__.py": "",
            "first.py": _tiny("First", "first"),
            "nested/__init__.py": "",
            "nested/second.py": _tiny("Second", "second"),
        }
    )
    package = importlib.import_module(FAKE_PACKAGE)

    assert set(load_architectures(package)) == {"first", "second"}


@pytest.mark.usefixtures("empty_registry")
def test_a_forgotten_decorator_is_reported(write_fake_package: object) -> None:
    """An Architecture defined without @register_architecture is listed; others not."""
    write_fake_package(  # type: ignore[operator]
        {
            "__init__.py": "",
            "kept.py": _tiny("Kept", "kept"),
            "forgotten.py": _tiny("Forgotten", "forgotten", registered=False),
        }
    )
    package = importlib.import_module(FAKE_PACKAGE)

    names = [cls.__name__ for cls in unregistered_architectures(package)]

    assert names == ["Forgotten"]


@pytest.mark.usefixtures("empty_registry")
def test_two_modules_registering_one_name_fail_the_load(
    write_fake_package: object,
) -> None:
    """A name clash across modules surfaces when the package is loaded."""
    write_fake_package(  # type: ignore[operator]
        {
            "__init__.py": "",
            "first.py": _tiny("First", "same"),
            "second.py": _tiny("Second", "same"),
        }
    )
    package = importlib.import_module(FAKE_PACKAGE)

    with pytest.raises(DuplicateArchitectureError):
        load_architectures(package)


def test_every_framework_architecture_is_registered() -> None:
    """Each Architecture the ML Framework ships carries its decorator."""
    assert unregistered_architectures(ml_framework.architectures) == []


def test_the_framework_registry_holds_baseline_cnn() -> None:
    """Loading the ML Framework's Architectures finds BaselineCNN by its name."""
    found = load_architectures(ml_framework.architectures)

    assert found["baseline_cnn"] is BaselineCNN
