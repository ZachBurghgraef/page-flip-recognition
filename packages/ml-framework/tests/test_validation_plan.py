"""Validation plans: a Split Strategy's shares and `k`, recommended, not enforced."""

from fractions import Fraction

import pytest

from ml_framework.profile import SetName, SplitStrategy
from ml_framework.validation_plan import (
    DEFAULT_K,
    RECOMMENDED_HOLDOUT_SPLIT,
    RECOMMENDED_SPLIT,
    ValidationPlan,
    recommendation,
    split_problems,
)


def _strategy(training: int, validation: int, test: int) -> SplitStrategy:
    """Return a Split Strategy of the given percentages, any the person picks."""
    shares = {
        SetName.TRAINING: Fraction(training, 100),
        SetName.VALIDATION: Fraction(validation, 100),
        SetName.TEST: Fraction(test, 100),
    }
    return SplitStrategy(
        name=f"{training}/{validation}/{test}",
        shares={name: share for name, share in shares.items() if share},
    )


@pytest.mark.parametrize(
    ("strategy", "recommended_k"),
    [
        (_strategy(70, 10, 20), 8),
        (_strategy(60, 20, 20), 4),
        (_strategy(64, 16, 20), 5),
        (_strategy(50, 30, 20), 3),  # 5:3 rounds to 2:1
        (_strategy(80, 0, 20), DEFAULT_K),
    ],
)
def test_the_recommended_k_folds_as_the_split_strategy_did(
    strategy: SplitStrategy, recommended_k: int
) -> None:
    """Training:Validation k-1:1, or the default with no Validation set."""
    assert ValidationPlan(strategy=strategy).recommended_k == recommended_k


@pytest.mark.parametrize("k", [None, 2, 3, 10])
def test_any_split_and_k_with_a_validation_set_can_run(k: int | None) -> None:
    """Ratios and k are the person's: nothing that can run is refused."""
    assert ValidationPlan(strategy=_strategy(50, 30, 20), k=k).problems() == []


def test_no_validation_set_needs_cross_validation() -> None:
    """Without either, nothing drives early stopping or scores a Trial.

    Cross-validation isn't offered for a neural network, so the advice is a
    Validation share (ADR 0007).
    """
    no_validation = _strategy(80, 0, 20)

    [problem] = ValidationPlan(strategy=no_validation).problems()
    assert "no Validation set" in problem
    assert "whose Split Strategy has a Validation share" in problem
    assert "CrossValidation(k" not in problem
    assert ValidationPlan(strategy=no_validation, k=3).problems() == []


def test_no_training_set_can_not_run() -> None:
    """There is nothing to fit weights on."""
    plan = ValidationPlan(strategy=_strategy(0, 50, 50))

    assert any("no Training share" in problem for problem in plan.problems())


def test_a_k_other_than_the_recommended_one_is_advised_on() -> None:
    """Advice names both k's; the recommended k gets none."""
    seventy = _strategy(70, 10, 20)

    assert ValidationPlan(strategy=seventy, k=8).recommendations() == []
    [advice] = ValidationPlan(strategy=seventy, k=5).recommendations()
    assert "k=8" in advice
    assert "k=5 is declared" in advice


def test_a_variant_build_is_recommended_70_10_20_and_no_k() -> None:
    """Shown and logged when a Dataset Variant is built; no k (ADR 0007)."""
    assert RECOMMENDED_SPLIT.name == "70/10/20"
    assert recommendation(_strategy(60, 20, 20)) == {"recommended_split": "70/10/20"}


@pytest.mark.parametrize(
    ("strategy", "holdout", "problem"),
    [
        (_strategy(80, 20, 0), None, "has no Test share and no Holdout is named"),
        (_strategy(70, 10, 20), ("new",), "has a Test share of 1/5, but the Holdout"),
        (_strategy(80, 20, 0), (), "A Holdout must name at least one Wave"),
    ],
)
def test_exactly_one_test_set_is_required(
    strategy: SplitStrategy, holdout: tuple[str, ...] | None, problem: str
) -> None:
    """A Test share or a Holdout: neither leaves the Candidate unscored."""
    [given] = split_problems(strategy, holdout)

    assert problem in given
    assert ValidationPlan(strategy=strategy, holdout=holdout, k=5).problems() == [given]


def test_a_holdout_with_training_and_validation_shares_can_run() -> None:
    """7/8 and 1/8 of the remaining Waves; the Holdout is the Test set."""
    plan = ValidationPlan(strategy=RECOMMENDED_HOLDOUT_SPLIT, holdout=("new",))

    assert plan.problems() == []
    assert plan.recommended_k == 8  # noqa: PLR2004 - from 7:1 alone


def test_a_holdout_variant_is_recommended_70_10() -> None:
    """With a Holdout, only the Training:Validation shares are recommended."""
    assert recommendation(_strategy(75, 25, 0), ("new",)) == {
        "recommended_split": "70:10"
    }
