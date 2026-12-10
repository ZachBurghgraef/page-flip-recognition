"""Experiment declarations: Pydantic models a person writes and an API can send.

An Experiment is one finalized Dataset Variant, one Data Pipeline and one
Architecture, tuned together by a Study (ADR 0004). `ExperimentDeclaration`
holds those choices with the Study and training settings. Choices are enums or
literals, and a choice that needs more fields, such as cross-validation's `k`,
is its own model, so an editor autocompletes them and Pydantic rejects a
missing field as it is written. A declaration round-trips through JSON and
exports a JSON Schema.

Parsing needs no data. What only the Dataset Variant can tell, its Unit,
whether it is finalized and its Split Strategy, is checked by
`ExperimentDeclaration.validate_variant`.

The ML Framework can't know a Project's Architectures, so a Project subclasses
`ExperimentDeclaration` and narrows `architecture` to the enum
`architecture_choice` builds from its registry.
"""

import enum
import pathlib
import runpy
from collections.abc import Mapping
from fractions import Fraction
from typing import Annotated, Any, Literal, Self

from pydantic import (
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from ml_framework.architectures import (
    ARCHITECTURES,
    Architecture,
    Choice,
    FloatRange,
    SearchSpace,
)
from ml_framework.experiments.pipeline import DataPipelineDeclaration, Declared
from ml_framework.profile import SetName, SplitStrategy
from ml_framework.variants import DatasetVariant

# The module-level name a declaration file binds its Experiment declaration to.
DECLARATION_NAME = "EXPERIMENT"


class VariantMismatchError(ValueError):
    """A declaration doesn't fit the Dataset Variant it names."""


def architecture_choice(
    architectures: Mapping[str, type[Architecture]],
) -> type[enum.StrEnum]:
    """Return an enum of the registered Architecture names, for `architecture`.

    Pass `load_architectures(package)`, so the choices are exactly the
    Architectures the Project can use.
    """
    return enum.StrEnum(  # type: ignore[return-value]
        "ArchitectureName",
        {name.upper(): name for name in sorted(architectures)},
        module=__name__,
    )


class CrossValidation(Declared):
    """Train each Trial on `k` folds of the non-Test examples (#11)."""

    k: int = Field(ge=2, description="The number of folds.")

    @model_validator(mode="before")
    @classmethod
    def _needs_k(cls, data: Any) -> Any:  # noqa: ANN401 - any input, as Pydantic passes it
        if isinstance(data, Mapping) and "k" not in data:
            msg = "CrossValidation needs k, the number of folds, such as k=5"
            raise ValueError(msg)
        return data


class StudySettings(Declared):
    """How the Study searches: how many Trials, and the metric it maximizes."""

    n_trials: int = Field(gt=0)
    metric: Literal["f1"] = "f1"
    direction: Literal["maximize"] = "maximize"


class TrainingSettings(Declared):
    """How each Trial trains and which of its checkpoints are kept."""

    max_epochs: int = Field(gt=0)
    early_stopping_patience: int = Field(gt=0)
    lag_every_epochs: int = Field(
        default=15,
        gt=0,
        description="Overwrite the `lag` checkpoint, kept beside `best`, this often.",
    )
    keep_pruned_checkpoints: bool = Field(
        default=True, description="Keep the checkpoints of Trials the Study prunes."
    )


class FloatRangeBounds(Declared):
    """A narrower `FloatRange` for one hyperparameter of the Search Space."""

    kind: Literal["float_range"] = "float_range"
    low: float
    high: float
    log: bool = False

    def build(self) -> FloatRange:
        """Return the Search Space bound."""
        return FloatRange(self.low, self.high, log=self.log)


class ChoiceBounds(Declared):
    """A narrower `Choice` for one hyperparameter of the Search Space."""

    kind: Literal["choice"] = "choice"
    options: tuple[JsonValue, ...] = Field(min_length=1)

    def build(self) -> Choice:
        """Return the Search Space bound."""
        return Choice(self.options)


Bounds = Annotated[FloatRangeBounds | ChoiceBounds, Field(discriminator="kind")]


def _narrowing_problem(
    name: str, default: FloatRange | Choice, narrowed: FloatRangeBounds | ChoiceBounds
) -> str | None:
    """Return why `narrowed` doesn't narrow `default`, or None if it does."""
    if isinstance(narrowed, FloatRangeBounds):
        return _range_problem(name, default, narrowed)
    return _choice_problem(name, default, narrowed)


def _range_problem(
    name: str, default: FloatRange | Choice, narrowed: FloatRangeBounds
) -> str | None:
    """Return why a narrowed FloatRange doesn't narrow `default`, or None."""
    try:
        narrowed.build()
    except ValueError as error:
        return f"{name}: {error}"
    if not isinstance(default, FloatRange):
        return f"{name} is a Choice of {list(default.options)}, not a FloatRange"
    if narrowed.log != default.log:
        return f"{name} keeps the default's log={default.log}"
    if narrowed.low < default.low or narrowed.high > default.high:
        return (
            f"{name} [{narrowed.low}, {narrowed.high}] is not within the "
            f"default [{default.low}, {default.high}]"
        )
    return None


def _choice_problem(
    name: str, default: FloatRange | Choice, narrowed: ChoiceBounds
) -> str | None:
    """Return why a narrowed Choice doesn't narrow `default`, or None.

    A Choice narrows a FloatRange when every option is a number within it.
    """
    if isinstance(default, Choice):
        outside = [o for o in narrowed.options if o not in default.options]
        if outside:
            return f"{name} options {outside} are not among {list(default.options)}"
        return None
    outside = [
        o
        for o in narrowed.options
        if not isinstance(o, int | float)
        or isinstance(o, bool)
        or not default.low <= o <= default.high
    ]
    if outside:
        return (
            f"{name} options {outside} are not numbers within the default "
            f"[{default.low}, {default.high}]"
        )
    return None


def _cross_validation_problem(
    cross_validation: CrossValidation | None, strategy: SplitStrategy
) -> str | None:
    """Return why the cross-validation choice doesn't fit the Split Strategy."""
    training = strategy.shares.get(SetName.TRAINING, Fraction(0))
    validation = strategy.shares.get(SetName.VALIDATION, Fraction(0))
    if validation == 0:
        if cross_validation is None:
            return (
                f"Split Strategy {strategy.name!r} has no Validation set, so the "
                "Experiment needs cross-validation: declare CrossValidation(k=...)"
            )
        return None
    if cross_validation is None:
        return None
    k = cross_validation.k
    if training == (k - 1) * validation:
        return None
    ratio = training / validation
    fitting = (
        f"k={ratio + 1}"
        if ratio.denominator == 1
        else "no k (its Training:Validation ratio is not whole)"
    )
    return (
        f"CrossValidation(k={k}) folds Training:Validation at {k - 1}:1, but Split "
        f"Strategy {strategy.name!r} was drawn and profiled at {ratio}:1; "
        f"{fitting} fits it, or declare no cross-validation"
    )


class ExperimentDeclaration(Declared):
    """One Experiment: a finalized Dataset Variant, a Data Pipeline and an Architecture.

    A Project subclasses it, narrowing `architecture` to its
    `architecture_choice` enum (and `project` to its own name).
    `search_space` may narrow the Architecture's default Search Space: each
    entry names one of its hyperparameters and gives bounds within the
    default's.
    """

    project: str = Field(min_length=1)
    name: str = Field(min_length=1, description="The Experiment's name.")
    dataset_run_id: str = Field(
        pattern=r"^[0-9a-f]{32}$",
        description="The MLflow run ID of a finalized Dataset Variant.",
    )
    data_pipeline: DataPipelineDeclaration
    architecture: str
    search_space: dict[str, Bounds] = Field(default_factory=dict)
    study: StudySettings
    cross_validation: CrossValidation | None = Field(
        description="None, or CrossValidation(k) to train each Trial on k folds."
    )
    training: TrainingSettings
    check: bool = Field(
        default=True, description="Run check() before the Study starts."
    )

    @field_validator("architecture")
    @classmethod
    def _registered(cls, architecture: str) -> str:
        if str(architecture) not in ARCHITECTURES:
            msg = (
                f"No Architecture is registered as {str(architecture)!r}; "
                f"choose one of {sorted(ARCHITECTURES)} (load_architectures "
                "registers them)"
            )
            raise ValueError(msg)
        return architecture

    @model_validator(mode="after")
    def _narrows_the_search_space(self) -> Self:
        default = self.architecture_class().search_space
        problems = [
            f"{name} is not in {self.architecture}'s Search Space {sorted(default)}"
            if name not in default
            else _narrowing_problem(name, default[name], bounds)
            for name, bounds in self.search_space.items()
        ]
        problems = [problem for problem in problems if problem is not None]
        if problems:
            msg = "search_space must narrow the Architecture's default: " + "; ".join(
                problems
            )
            raise ValueError(msg)
        return self

    def architecture_class(self) -> type[Architecture]:
        """Return the registered Architecture the declaration names."""
        return ARCHITECTURES[str(self.architecture)]

    def resolved_search_space(self) -> SearchSpace:
        """Return the Architecture's default Search Space, with the narrowed bounds."""
        default = self.architecture_class().search_space
        narrowed = {name: bounds.build() for name, bounds in self.search_space.items()}
        return SearchSpace(**{**default, **narrowed})

    def validate_variant(self, variant: DatasetVariant) -> None:
        """Check the declaration against the Dataset Variant it names.

        Raise `VariantMismatchError` listing every problem: a draft variant,
        another run than `dataset_run_id`, an Architecture that takes another
        Unit, or a cross-validation choice that doesn't fit the variant's Split
        Strategy.
        """
        spec = variant.spec
        architecture = self.architecture_class()
        problems = []
        if not variant.finalized:
            problems.append(
                f"Dataset Variant {spec.name!r} is a draft; only a finalized "
                "Dataset Variant feeds an Experiment"
            )
        elif variant.run_id != self.dataset_run_id:
            problems.append(
                f"The declaration names run {self.dataset_run_id}, but Dataset "
                f"Variant {spec.name!r} is run {variant.run_id}"
            )
        if architecture.unit != spec.unit:
            problems.append(
                f"Architecture {architecture.name!r} takes the {architecture.unit} "
                f"Unit, but Dataset Variant {spec.name!r} has the {spec.unit} Unit"
            )
        cross_validation = _cross_validation_problem(
            self.cross_validation, spec.strategy
        )
        if cross_validation is not None:
            problems.append(cross_validation)
        if problems:
            raise VariantMismatchError(
                f"Experiment {self.name!r} doesn't fit its Dataset Variant: "
                + "; ".join(problems)
            )


def load_declaration(path: pathlib.Path) -> ExperimentDeclaration:
    """Run a declaration file and return the `EXPERIMENT` it declares.

    Running it validates the declaration; no data is read. Raise TypeError if
    the file binds no `ExperimentDeclaration` to `EXPERIMENT`.
    """
    declaration = runpy.run_path(str(path)).get(DECLARATION_NAME)
    if not isinstance(declaration, ExperimentDeclaration):
        msg = f"{path} must bind an Experiment declaration to {DECLARATION_NAME}"
        raise TypeError(msg)
    return declaration
