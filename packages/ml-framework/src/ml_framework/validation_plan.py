"""Validation plans: a Split Strategy's shares and the cross-validation `k`, together.

A Dataset Variant fixes the shares when it is built; an Experiment declaration
chooses `k` (or no cross-validation). Both are a person's choices. The ML
Framework only recommends: a 70/10/20 Split (70:10 of the remaining Waves,
with a Holdout) when a variant is built, and, once a `k` is declared, the one
that splits the non-Test examples Training:Validation as the Split Strategy
did. It refuses only what can't run at all.

Cross-validation is not offered for training a neural network (ADR 0007),
and every Architecture today is one, so a variant's recommendation names no
`k`, and a Split Strategy with no Validation share can't train one.

The Test set comes from exactly one place: the Split Strategy's Test share,
or a Holdout's Waves. `split_problems` refuses neither or both.
"""

from collections.abc import Collection
from fractions import Fraction

from pydantic import BaseModel, ConfigDict, Field

from ml_framework.profile import SetName, SplitStrategy

# Recommended when nothing else suggests a `k`, and the default of a declared
# cross-validation.
DEFAULT_K = 5

RECOMMENDED_SPLIT = SplitStrategy(
    name="70/10/20",
    shares={
        SetName.TRAINING: Fraction(7, 10),
        SetName.VALIDATION: Fraction(1, 10),
        SetName.TEST: Fraction(2, 10),
    },
)
# With a Holdout as the Test set: 70/10/20's Training:Validation ratio.
RECOMMENDED_HOLDOUT_SPLIT = SplitStrategy(
    name="70:10",
    shares={SetName.TRAINING: Fraction(7, 8), SetName.VALIDATION: Fraction(1, 8)},
)


def split_problems(
    strategy: SplitStrategy, holdout: Collection[str] | None = None
) -> list[str]:
    """Return why `strategy` and `holdout` can't make a usable Split, if they can't.

    There must be a Training share, to fit weights on, and a Test set, to
    score the Candidate on unseen data: either a Test share or a Holdout,
    never both, so nothing is silently ignored. With a Holdout, the Training
    and Validation shares divide the remaining Waves and add up to 1.
    """
    problems = []
    test_share = strategy.shares.get(SetName.TEST, Fraction(0))
    if strategy.shares.get(SetName.TRAINING, Fraction(0)) == 0:
        problems.append(
            f"Split Strategy {strategy.name!r} has no Training share, so there is "
            "no Training set to fit weights on"
        )
    if holdout is not None and not holdout:
        problems.append("A Holdout must name at least one Wave")
    elif holdout is None and test_share == 0:
        problems.append(
            f"Split Strategy {strategy.name!r} has no Test share and no Holdout is "
            "named, so no Test set would ever score the Candidate: give a Test "
            "share or name a Holdout"
        )
    elif holdout is not None and test_share != 0:
        problems.append(
            f"Split Strategy {strategy.name!r} has a Test share of {test_share}, "
            f"but the Holdout {sorted(holdout)} is the Test set; with a Holdout, "
            "give only Training and Validation shares, such as 7/8 and 1/8"
        )
    return problems


class ValidationPlan(BaseModel):
    """How Trials are validated: a Split Strategy, and `k` folds or none.

    With `k`, each Trial trains on k folds of the non-Test examples; without,
    on the Training set, validated on the Validation set. `holdout` is the
    variant's Holdout, if it has one.
    """

    model_config = ConfigDict(frozen=True)

    strategy: SplitStrategy
    holdout: tuple[str, ...] | None = None
    k: int | None = Field(default=None, ge=2)

    @property
    def training_share(self) -> Fraction:
        """Return the Split Strategy's Training share."""
        return self.strategy.shares.get(SetName.TRAINING, Fraction(0))

    @property
    def validation_share(self) -> Fraction:
        """Return the Split Strategy's Validation share."""
        return self.strategy.shares.get(SetName.VALIDATION, Fraction(0))

    @property
    def recommended_k(self) -> int:
        """Return the `k` whose folds split Training:Validation as the Strategy did.

        That is the ratio the Split was drawn at; the Test share, or the
        Holdout, plays no part. With no Validation share, `DEFAULT_K`.
        """
        if self.validation_share == 0:
            return DEFAULT_K
        return max(2, round(self.training_share / self.validation_share) + 1)

    @property
    def recommended_split(self) -> SplitStrategy:
        """Return 70/10/20, or its 70:10 Training:Validation with a Holdout."""
        return RECOMMENDED_SPLIT if self.holdout is None else RECOMMENDED_HOLDOUT_SPLIT

    def problems(self) -> list[str]:
        """Return why Trials can't be trained, validated or tested, if they can't."""
        problems = split_problems(self.strategy, self.holdout)
        if self.validation_share == 0 and self.k is None:
            problems.append(
                f"Split Strategy {self.strategy.name!r} has no Validation set and "
                "no cross-validation is declared, so nothing drives early "
                "stopping or scores a Trial: build a Dataset Variant whose Split "
                "Strategy has a Validation share (cross-validation is not "
                "offered for a neural network, ADR 0007)"
            )
        return problems

    def recommendations(self) -> list[str]:
        """Return advice on `k`, when one is declared that isn't the recommended one."""
        if self.k is None or self.k == self.recommended_k:
            return []
        advice = (
            f"k={self.recommended_k} would fold Training:Validation as Split "
            f"Strategy {self.strategy.name!r} was drawn and profiled; k={self.k} "
            "is declared"
        )
        return [advice]


def recommendation(
    strategy: SplitStrategy, holdout: Collection[str] | None = None
) -> dict[str, str]:
    """Return the recommended Split Strategy for a variant drawn by `strategy`.

    Shown and logged when a Dataset Variant is built, as advice only. It
    recommends no cross-validation `k`: cross-validation is not offered for
    training a neural network, which every Architecture today is (ADR 0007).
    """
    plan = ValidationPlan(
        strategy=strategy, holdout=None if holdout is None else tuple(holdout)
    )
    return {"recommended_split": plan.recommended_split.name}
