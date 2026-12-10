"""Validation plans: a Split Strategy's shares and the cross-validation `k`, together.

A Dataset Variant fixes the shares when it is built; an Experiment declaration
chooses `k` (or no cross-validation). Both are a person's choices. The ML
Framework only recommends: a `k` that splits the non-Test examples
Training:Validation as the Split Strategy did, and a 70/10/20 Split. It
refuses only what can't run at all.
"""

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


def missing_sets(strategy: SplitStrategy) -> list[str]:
    """Return why `strategy` can't make a usable Split: no Training or Test share.

    Without a Training set there is nothing to fit weights on; without a Test
    set the Candidate is never scored on unseen data. Either refuses a
    Dataset Variant when it is drawn, and an Experiment on an older one.
    """
    problems = []
    if strategy.shares.get(SetName.TRAINING, 0) == 0:
        problems.append(
            f"Split Strategy {strategy.name!r} has no Training share, so there is "
            "no Training set to fit weights on"
        )
    if strategy.shares.get(SetName.TEST, 0) == 0:
        problems.append(
            f"Split Strategy {strategy.name!r} has no Test share, so no Test set "
            "would ever score the Candidate"
        )
    return problems


class ValidationPlan(BaseModel):
    """How Trials are validated: a Split Strategy, and `k` folds or none.

    With `k`, each Trial trains on k folds of the non-Test examples; without,
    on the Training set, validated on the Validation set.
    """

    model_config = ConfigDict(frozen=True)

    strategy: SplitStrategy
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

        That is the ratio the Dataset Profile judged viability at. With no
        Validation share, `DEFAULT_K`.
        """
        if self.validation_share == 0:
            return DEFAULT_K
        return max(2, round(self.training_share / self.validation_share) + 1)

    def problems(self) -> list[str]:
        """Return why Trials can't be trained, validated or tested, if they can't."""
        problems = missing_sets(self.strategy)
        if self.validation_share == 0 and self.k is None:
            problems.append(
                f"Split Strategy {self.strategy.name!r} has no Validation set and "
                "no cross-validation is declared, so nothing drives early "
                "stopping or scores a Trial: declare CrossValidation(k=...)"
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


def recommendation(strategy: SplitStrategy) -> dict[str, str]:
    """Return the recommended Split Strategy and `k` for a variant drawn by `strategy`.

    Shown and logged when a Dataset Variant is built, as advice only.
    """
    return {
        "recommended_split": RECOMMENDED_SPLIT.name,
        "recommended_k": str(ValidationPlan(strategy=strategy).recommended_k),
    }
