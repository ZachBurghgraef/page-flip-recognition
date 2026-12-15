"""Search Spaces: the hyperparameter bounds an Architecture lets a Study explore.

An Architecture declares its default Search Space. Each hyperparameter is a
`FloatRange` or a `Choice`, and `SearchSpace.suggest` draws one point from it
for a Trial.
"""

import dataclasses
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import optuna


@dataclasses.dataclass(frozen=True)
class FloatRange:
    """A float between `low` and `high`, sampled on a log scale if `log`."""

    low: float
    high: float
    log: bool = False

    def __post_init__(self) -> None:
        """Refuse an empty range, or a log range that reaches zero."""
        if not self.low < self.high:
            msg = f"FloatRange needs low < high, got {self.low} and {self.high}"
            raise ValueError(msg)
        if self.log and self.low <= 0:
            msg = f"A log-scale FloatRange needs low > 0, got {self.low}"
            raise ValueError(msg)

    def suggest(self, trial: optuna.Trial, name: str) -> float:
        """Ask the Trial for a value of `name` in this range."""
        return trial.suggest_float(name, self.low, self.high, log=self.log)


@dataclasses.dataclass(frozen=True)
class Choice:
    """One of a fixed set of `options`."""

    options: tuple[Any, ...]

    def __init__(self, options: Sequence[Any]) -> None:
        """Store the options as a tuple, refusing an empty set."""
        if not options:
            msg = "Choice needs at least one option"
            raise ValueError(msg)
        object.__setattr__(self, "options", tuple(options))

    def suggest(self, trial: optuna.Trial, name: str) -> Any:  # noqa: ANN401
        """Ask the Trial to pick one of the options for `name`."""
        return trial.suggest_categorical(name, self.options)


Hyperparameter = FloatRange | Choice


@dataclasses.dataclass(frozen=True)
class SearchSpace(Mapping[str, Hyperparameter]):
    """The bounds of each hyperparameter a Study may tune, by name."""

    bounds: Mapping[str, Hyperparameter]

    def __init__(self, **bounds: Hyperparameter) -> None:
        """Declare the bounds by hyperparameter name."""
        object.__setattr__(self, "bounds", dict(bounds))

    def __getitem__(self, name: str) -> Hyperparameter:
        """Return the bounds of one hyperparameter."""
        return self.bounds[name]

    def __iter__(self) -> Iterator[str]:
        """Iterate over the hyperparameter names."""
        return iter(self.bounds)

    def __len__(self) -> int:
        """Return how many hyperparameters the Search Space bounds."""
        return len(self.bounds)

    def suggest(self, trial: optuna.Trial) -> dict[str, Any]:
        """Draw one point of the Search Space for a Trial, by hyperparameter name."""
        return {name: bound.suggest(trial, name) for name, bound in self.items()}
