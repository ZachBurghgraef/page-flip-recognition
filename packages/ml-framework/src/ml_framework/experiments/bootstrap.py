"""A bootstrap confidence interval that resamples whole Groups.

Items of one Group are not independent, so resampling Items one by one would
make an interval too narrow. `group_bootstrap` draws whole Groups with
replacement instead, and recomputes the statistic on each resample's Items.
"""

import dataclasses
from collections.abc import Callable, Sequence

import numpy as np


@dataclasses.dataclass(frozen=True)
class ConfidenceInterval:
    """A statistic on every example, and the percentile interval around it."""

    estimate: float
    low: float
    high: float
    confidence: float
    resamples: int


def group_bootstrap(
    statistic: Callable[[np.ndarray], float],
    groups: Sequence[object],
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> ConfidenceInterval:
    """Return `statistic` on every example, with a Group-resampled interval.

    `groups[i]` is example `i`'s Group. `statistic` takes the indices of the
    examples to score (with repeats) and returns a float. Each of `resamples`
    resamples draws as many Groups as there are, with replacement, and keeps
    every example of each draw. The interval is the central `confidence`
    share of the resampled statistics.
    """
    if resamples < 1:
        msg = f"A bootstrap needs at least one resample, got {resamples}"
        raise ValueError(msg)
    if not 0 < confidence < 1:
        msg = f"confidence must be between 0 and 1, got {confidence}"
        raise ValueError(msg)
    if len(groups) == 0:
        msg = "A bootstrap needs at least one example"
        raise ValueError(msg)
    _, codes = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    members = [np.flatnonzero(codes == code) for code in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    values = np.array(
        [
            statistic(
                np.concatenate(
                    [members[g] for g in rng.integers(0, len(members), len(members))]
                )
            )
            for _ in range(resamples)
        ]
    )
    tail = (1 - confidence) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return ConfidenceInterval(
        estimate=float(statistic(np.arange(len(groups)))),
        low=float(low),
        high=float(high),
        confidence=confidence,
        resamples=resamples,
    )
