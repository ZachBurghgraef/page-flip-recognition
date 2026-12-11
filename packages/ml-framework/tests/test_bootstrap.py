"""`group_bootstrap`: an interval that resamples whole Groups, never single Items."""

import numpy as np
import pytest

from ml_framework.experiments import ConfidenceInterval, group_bootstrap

# Three Groups of sizes 1, 2 and 3; example i's value is its Group's number.
GROUPS = ["a", "b", "b", "c", "c", "c"]
VALUES = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 3.0])


def _mean(indices: np.ndarray) -> float:
    return float(VALUES[indices].mean())


def test_the_estimate_is_the_statistic_on_every_example() -> None:
    """The point estimate is not a resampled one."""
    interval = group_bootstrap(_mean, GROUPS, resamples=50, confidence=0.9, seed=0)

    assert interval.estimate == pytest.approx(VALUES.mean())
    assert interval.low <= interval.estimate <= interval.high
    assert (interval.confidence, interval.resamples) == (0.9, 50)


def test_each_resample_draws_whole_groups_as_many_as_there_are() -> None:
    """A drawn Group brings every one of its examples; three Groups per draw."""
    drawn: list[np.ndarray] = []

    def record(indices: np.ndarray) -> float:
        drawn.append(indices)
        return 0.0

    group_bootstrap(record, GROUPS, resamples=30, confidence=0.9, seed=1)

    members = {"a": [0], "b": [1, 2], "c": [3, 4, 5]}
    for indices in drawn[:-1]:  # the last call scores every example
        groups = [GROUPS[i] for i in indices]
        counts = {g: groups.count(g) // len(members[g]) for g in set(groups)}
        assert sum(counts.values()) == len(members)
        for group, times in counts.items():
            assert sorted(i for i in indices if GROUPS[i] == group) == sorted(
                members[group] * times
            )
    assert drawn[-1].tolist() == list(range(len(GROUPS)))


def test_the_interval_spans_the_central_share_of_the_resamples() -> None:
    """With one value per Group, the 0% to 100% range is every Group's value."""
    interval = group_bootstrap(
        _mean, ["a", "b", "c"], resamples=200, confidence=0.999, seed=0
    )
    narrow = group_bootstrap(
        _mean, ["a", "b", "c"], resamples=200, confidence=0.5, seed=0
    )

    assert interval.low >= 1.0
    assert interval.high <= 3.0  # noqa: PLR2004
    assert narrow.high - narrow.low < interval.high - interval.low


def test_the_same_seed_gives_the_same_interval() -> None:
    """Seeded, so a Candidate's interval can be reproduced."""
    first = group_bootstrap(_mean, GROUPS, resamples=40, confidence=0.9, seed=7)

    assert group_bootstrap(_mean, GROUPS, resamples=40, confidence=0.9, seed=7) == (
        first
    )
    assert isinstance(first, ConfidenceInterval)


@pytest.mark.parametrize(
    ("groups", "resamples", "confidence", "problem"),
    [
        (GROUPS, 0, 0.9, "at least one resample"),
        (GROUPS, 10, 1.0, "between 0 and 1"),
        (GROUPS, 10, 0.0, "between 0 and 1"),
        ([], 10, 0.9, "at least one example"),
    ],
)
def test_a_bootstrap_that_cannot_run_is_refused(
    groups: list[str], resamples: int, confidence: float, problem: str
) -> None:
    """No resamples, a confidence outside (0, 1), or nothing to resample."""
    with pytest.raises(ValueError, match=problem):
        group_bootstrap(
            _mean, groups, resamples=resamples, confidence=confidence, seed=0
        )
