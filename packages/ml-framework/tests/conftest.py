"""Fixtures shared by the ML Framework's tests."""

from collections.abc import Iterator

import pytest

from ml_framework.architectures import ARCHITECTURES
from ml_framework.architectures.baseline_cnn import BaselineCNN


class ClassicalStandIn(BaselineCNN):
    """BaselineCNN under another name, declared not to be a neural network.

    Cross-validation is refused for a neural network (ADR 0007), and every
    real Architecture is one. This stands in for the classical model the
    machinery is kept for, so its tests can still declare `CrossValidation(k)`.
    It is registered only while a test asks for it.
    """

    name = "classical_stand_in"
    neural_network = False


def _registered() -> Iterator[str]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(ARCHITECTURES, ClassicalStandIn.name, ClassicalStandIn)
        yield ClassicalStandIn.name


@pytest.fixture
def classical_stand_in() -> Iterator[str]:
    """Register `ClassicalStandIn` for one test, and return its name."""
    yield from _registered()


@pytest.fixture(scope="module")
def classical_stand_in_for_module() -> Iterator[str]:
    """Register `ClassicalStandIn` for a module's fixtures, and return its name."""
    yield from _registered()
