"""The Architecture contract: each Architecture runs on its own example input.

The contract is parametrized by the registry, so an Architecture added to the
ML Framework is held to it here with no test of its own.
"""

from typing import ClassVar

import pytest
import torch
from torch import nn

from ml_framework.architectures import (
    ARCHITECTURES,
    Architecture,
    Choice,
    FloatRange,
    SearchSpace,
    load_architectures,
)
from ml_framework.profile import Unit
from ml_framework.testing.architectures import (
    assert_architecture_contract,
    sample_search_space,
)


@pytest.mark.parametrize("name", sorted(load_architectures()))
def test_every_registered_architecture_passes_the_contract(name: str) -> None:
    """Defaults and five sampled points each build and give (batch, num_outputs)."""
    assert_architecture_contract(ARCHITECTURES[name], num_outputs=2)


class Rows(Architecture):
    """Rank-1 examples into a hidden layer of `width`."""

    name = "test_rows"
    unit = Unit.ITEM
    input_rank = 1
    search_space = SearchSpace(width=Choice([4, 8]))

    def build_network(
        self, input_shape: tuple[int, ...], num_outputs: int, width: int = 4
    ) -> nn.Module:
        """Return two linear layers."""
        [size] = input_shape
        return nn.Sequential(nn.Linear(size, width), nn.Linear(width, num_outputs))


def test_the_default_example_input_is_small_along_every_axis() -> None:
    """A batch of two, 16 along each axis of the input rank, the same per seed."""
    batch = Rows.example_input()

    assert tuple(batch.shape) == (2, 16)
    assert batch.dtype == torch.float32
    assert torch.equal(Rows.example_input(), batch)
    assert not torch.equal(Rows.example_input(seed=1), batch)


def test_an_architecture_may_set_its_own_example_input_shape() -> None:
    """One ClassVar, when 16 along every axis doesn't fit."""

    class LongRows(Rows):
        example_input_shape: ClassVar[tuple[int, ...]] = (40,)

    assert tuple(LongRows.example_input(batch_size=3).shape) == (3, 40)


def test_a_point_that_cannot_build_fails_the_contract_and_is_named() -> None:
    """A width the network can't take is a TypeError, reported as the contract's."""

    class WordWidth(Rows):
        search_space = SearchSpace(width=Choice(["wide"]))

    with pytest.raises(AssertionError, match=r"test_rows at \{'width': 'wide'\}"):
        assert_architecture_contract(WordWidth, num_outputs=1)


def test_a_network_of_the_wrong_output_shape_fails_the_contract() -> None:
    """The output must be (batch, num_outputs) at every point."""

    class OneTooMany(Rows):
        def build_network(
            self, input_shape: tuple[int, ...], num_outputs: int, width: int = 4
        ) -> nn.Module:
            return super().build_network(input_shape, num_outputs + 1, width)

    with pytest.raises(AssertionError, match="per example, not"):
        assert_architecture_contract(OneTooMany, num_outputs=1)


SPACE = SearchSpace(
    learning_rate=FloatRange(1e-5, 1e-2, log=True),
    width=Choice([32, 64]),
)


def test_sample_search_space_draws_reproducible_points_within_the_bounds() -> None:
    """Every point names every hyperparameter; the seed fixes the points."""
    points = sample_search_space(SPACE, n_points=10, seed=3)

    assert len(points) == 10  # noqa: PLR2004
    assert all(set(point) == {"learning_rate", "width"} for point in points)
    assert all(1e-5 <= point["learning_rate"] <= 1e-2 for point in points)  # noqa: PLR2004
    assert {point["width"] for point in points} <= {32, 64}
    assert sample_search_space(SPACE, n_points=10, seed=3) == points


def test_a_choice_a_studys_storage_cannot_keep_fails_sampling() -> None:
    """Optuna only warns about a list option; sampling for a test raises."""
    with pytest.raises(UserWarning, match="persistent storage"):
        sample_search_space(SearchSpace(sizes=Choice([[1, 2], [3]])), n_points=1)
