"""The Architecture contract every Architecture must pass, and Search Space samples.

`assert_architecture_contract` needs no Data Pipeline and no data: an
Architecture runs on its own `example_input`. A test parametrized over a
registry runs it for every Architecture there, so a new one is covered with
no test code of its own:

    @pytest.mark.parametrize("name", sorted(load_architectures(package)))
    def test_the_architecture_contract(name: str) -> None:
        assert_architecture_contract(ARCHITECTURES[name], num_outputs=1)
"""

import warnings
from typing import Any

import optuna
import torch

from ml_framework.architectures import Architecture, SearchSpace

# How many points of an Architecture's default Search Space the contract builds.
CONTRACT_POINTS = 5


def sample_search_space(
    search_space: SearchSpace, *, n_points: int, seed: int = 0
) -> list[dict[str, Any]]:
    """Draw `n_points` points of `search_space` as a Study's Trials would get them.

    Each point is drawn by an Optuna Trial of a throwaway in-memory Study with
    a seeded random sampler, through `SearchSpace.suggest`, so bounds Optuna
    can't sample raise here as they would in a Study. A warning raises too,
    such as Optuna's about a Choice option that a Study's persistent storage
    can't keep. The same seed gives the same points.
    """
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return [search_space.suggest(study.ask()) for _ in range(n_points)]


def assert_architecture_contract(
    architecture: type[Architecture],
    *,
    num_outputs: int,
    n_points: int = CONTRACT_POINTS,
    seed: int = 0,
) -> None:
    """Assert that `architecture` builds and runs on its own example input.

    It is built with its defaults, then at `n_points` points sampled from its
    default Search Space; each network takes `architecture.example_input()`
    to (batch, num_outputs). Raise AssertionError naming the point that
    failed and why.
    """
    features = architecture.example_input(seed=seed)
    input_shape = tuple(features.shape[1:])
    expected = (len(features), num_outputs)
    points = [
        {},
        *sample_search_space(architecture.search_space, n_points=n_points, seed=seed),
    ]
    for point in points:
        where = f"{architecture.name} at {point or 'its defaults'} on {input_shape}"
        try:
            model = architecture(
                input_shape=input_shape, num_outputs=num_outputs, **point
            ).eval()
            with torch.no_grad():
                outputs = model(features)
        except (ValueError, TypeError, RuntimeError) as error:
            msg = f"{where} failed: {error}"
            raise AssertionError(msg) from error
        if tuple(outputs.shape) != expected:
            msg = f"{where} gave {tuple(outputs.shape)}, not {expected}"
            raise AssertionError(msg)
