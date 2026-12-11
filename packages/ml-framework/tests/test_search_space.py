"""A Search Space bounds each hyperparameter and draws one point of it per Trial."""

import optuna
import pytest

from ml_framework.architectures import (
    Choice,
    FloatRange,
    SearchSpace,
    load_architectures,
)
from ml_framework.testing import sample_search_space

LEARNING_RATE = FloatRange(1e-5, 1e-2, log=True)
DROPOUT_RATE = FloatRange(0.2, 0.6)
WIDTHS = (32, 64)
SPACE = SearchSpace(
    learning_rate=LEARNING_RATE,
    dropout_rate=DROPOUT_RATE,
    width=Choice(WIDTHS),
)


def test_a_fixed_trial_gets_back_the_values_it_fixes() -> None:
    """Sampling with an Optuna FixedTrial returns its values, by name."""
    point = {"learning_rate": 1e-3, "dropout_rate": 0.3, "width": 64}

    assert SPACE.suggest(optuna.trial.FixedTrial(point)) == point


def test_a_study_samples_only_inside_the_bounds() -> None:
    """Every point a throwaway Study draws lies inside each hyperparameter's bounds."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    points = []
    study.optimize(lambda trial: points.append(SPACE.suggest(trial)) or 0.0, 20)

    assert {frozenset(p) for p in points} == {frozenset(SPACE)}
    for name, bound in [
        ("learning_rate", LEARNING_RATE),
        ("dropout_rate", DROPOUT_RATE),
    ]:
        assert all(bound.low <= p[name] <= bound.high for p in points)
    assert {p["width"] for p in points} <= set(WIDTHS)


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: FloatRange(1.0, 1.0), id="empty-range"),
        pytest.param(lambda: FloatRange(0.0, 1.0, log=True), id="log-from-zero"),
        pytest.param(lambda: Choice([]), id="no-options"),
    ],
)
def test_bounds_that_cannot_be_sampled_are_refused(make: object) -> None:
    """An empty range, a log range from zero, or a Choice of nothing raise."""
    with pytest.raises(ValueError, match=r"\w"):
        make()  # type: ignore[operator]


@pytest.mark.parametrize("name", sorted(load_architectures()))
def test_every_architectures_search_space_can_be_sampled(name: str) -> None:
    """A Study can draw points of each registered Architecture's default.

    Parametrized by the registry, so an Architecture added to the ML Framework
    is sampled here with no test of its own. Whether each point builds needs an
    input shape, so a Project's tests check that for its Data Pipelines.
    """
    architecture = load_architectures()[name]

    points = sample_search_space(architecture.search_space, n_points=5)

    assert all(set(point) == set(architecture.search_space) for point in points)
