"""Architectures register by name; the loader finds them by walking a package."""

import importlib
import pathlib
import subprocess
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
    input_rank = 1
    search_space = SearchSpace(width=Choice([2]))

    def build_network(self, input_shape, num_outputs, width=2):
        hidden = nn.Linear(input_shape[0], width)
        return nn.Sequential(hidden, nn.Linear(width, num_outputs))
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
        input_rank = 1
        search_space = SearchSpace(width=Choice([2]), learning_rate=Choice([0.1]))

        def build_network(
            self, input_shape: tuple[int, ...], num_outputs: int, width: int = 2
        ) -> nn.Module:
            return nn.Linear(input_shape[0] * width, num_outputs)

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
def test_a_search_space_naming_something_it_does_not_take_is_refused() -> None:
    """A typo in a Search Space key fails at registration, naming the key."""
    tiny = _tiny_class("tiny")
    tiny.search_space = SearchSpace(widht=Choice([2]))

    with pytest.raises(ValueError, match="widht"):
        register_architecture(tiny)


@pytest.mark.usefixtures("empty_registry")
def test_a_class_without_a_search_space_cannot_register() -> None:
    """Each required declaration, such as the Search Space, must be there."""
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

    assert {"first", "second"} <= set(load_architectures(package))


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


def test_loading_finds_the_frameworks_architectures_in_a_fresh_interpreter() -> None:
    """Nothing imported beforehand: load_architectures() still finds BaselineCNN."""
    code = (
        "from ml_framework.architectures import load_architectures; "
        "print(sorted(load_architectures()))"
    )

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert "'baseline_cnn'" in result.stdout


def test_the_framework_registry_holds_baseline_cnn() -> None:
    """Loading the ML Framework's Architectures finds BaselineCNN by its name."""
    found = load_architectures()

    assert found["baseline_cnn"] is BaselineCNN
