"""Fixtures shared by the ML Framework's tests."""

from collections.abc import Iterator

import pytest

from ml_framework.architectures import ARCHITECTURES
from ml_framework.architectures.baseline_cnn import BaselineCNN


class ClassicalStandIn(BaselineCNN):
    """BaselineCNN under another name, falsely declared not a neural network.

    A deliberate, test-only fiction: it is a torch network, and a real
    Architecture must never do this. It stands in for the non-network model
    the cross-validation machinery is kept for (ADR 0007), so that
    machinery's tests can still declare `CrossValidation(k)`. It is
    registered only while a test asks for it.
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
