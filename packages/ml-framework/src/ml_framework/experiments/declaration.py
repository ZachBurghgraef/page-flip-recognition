"""Experiment declarations: Pydantic models a person writes and an API can send.

An Experiment is one finalized Dataset Variant, one Data Pipeline and one
Architecture, tuned together by a Study (ADR 0004). `ExperimentDeclaration`
holds those choices with the Study and training settings. Choices are enums or
literals, and a choice that needs more fields, such as cross-validation's `k`,
is its own model, so an editor autocompletes them and Pydantic rejects a
missing field as it is written. A declaration round-trips through JSON and
exports a JSON Schema.

Cross-validation is not offered for training a neural network (ADR 0007),
and every Architecture today is one, so parsing refuses `CrossValidation(k)`
with one. The machinery stays for a classical model, once the ML Framework
supports one.

Parsing needs no data. What only the Dataset Variant can tell, its Unit,
whether it is finalized and whether its Split Strategy and the declared `k`
can run at all, is checked by `ExperimentDeclaration.validate_variant`, which
returns advice (a recommended `k`) without enforcing it.

The ML Framework can't know a Project's Architectures or metrics, so a Project
subclasses `ExperimentDeclaration` and `StudySettings`, narrowing
`architecture` to the enum `architecture_choice` builds from its registry,
and the Study's metrics to the one `metric_choice` builds from its metric set.
"""

import enum
import pathlib
import runpy
from collections.abc import Mapping
from typing import Annotated, Literal, Self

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
from ml_framework.training.components import MetricSet
from ml_framework.validation_plan import DEFAULT_K, ValidationPlan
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


def metric_choice(metric_set: MetricSet) -> type[enum.StrEnum]:
    """Return an enum of what a Study can optimize and log: `loss` and each metric.

    Pass the Project's `TrainingComponents.metrics`, so the choices are exactly
    the metrics its Trials log, each as `val_<metric>` on the Validation set.
    """
    names = ["loss", *sorted(metric_set.make())]
    return enum.StrEnum(  # type: ignore[return-value]
        "MetricName", {name.upper(): name for name in names}, module=__name__
    )


class CrossValidation(Declared):
    """Train each Trial on `k` folds of the non-Test examples (#11).

    The folds are drawn with `seed`, or with the Dataset Variant's own seed
    (the one its Split was drawn with) if None. Not offered for a neural
    network (ADR 0007): a declaration refuses it with one.
    """

    k: int = Field(default=DEFAULT_K, ge=2, description="The number of folds.")
    seed: int | None = Field(
        default=None,
        description="The seed the folds are drawn with; None uses the variant's.",
    )


class StudySettings(Declared):
    """How the Study searches: how many Trials, and which metric it optimizes.

    `objective` and `additional_metrics` name metrics of the Project's metric
    set, or `loss`, as measured on the Validation set. A Project narrows them
    to its `metric_choice` enum.
    """

    n_trials: int = Field(gt=0)
    objective: str = Field(
        min_length=1, description="The Validation set metric each Trial is scored by."
    )
    direction: Literal["maximize", "minimize"]
    additional_metrics: tuple[str, ...] = Field(
        default=(), description="Metrics logged with the objective for each Trial."
    )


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
        description=(
            "None, or CrossValidation(k) to train each Trial on k folds; "
            "refused for a neural-network Architecture (ADR 0007)."
        )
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

    @model_validator(mode="after")
    def _no_cross_validation_for_a_neural_network(self) -> Self:
        architecture = self.architecture_class()
        if self.cross_validation is not None and architecture.neural_network:
            msg = (
                f"Cross-validation is not offered for training a neural network, "
                f"and Architecture {architecture.name!r} is one: declare "
                "cross_validation=None and validate on the Dataset Variant's "
                "Validation set. How cross-validation should choose the "
                "Candidate's epochs, seed its folds and score its Trials is still "
                "open for neural networks (ADR 0007)"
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

    def validation_plan(self, variant: DatasetVariant) -> ValidationPlan:
        """Return the variant's Split Strategy with the declared `k`, if any."""
        k = None if self.cross_validation is None else self.cross_validation.k
        spec = variant.spec
        return ValidationPlan(strategy=spec.strategy, holdout=spec.holdout, k=k)

    def validate_variant(self, variant: DatasetVariant) -> list[str]:
        """Check the declaration against the Dataset Variant it names.

        Raise `VariantMismatchError` listing every problem: a draft variant,
        another run than `dataset_run_id`, an Architecture that takes another
        Unit, or a validation plan that can't run (`ValidationPlan.problems`).
        Return the plan's recommendations, which are advice only.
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
        plan = self.validation_plan(variant)
        problems += plan.problems()
        if problems:
            raise VariantMismatchError(
                f"Experiment {self.name!r} doesn't fit its Dataset Variant: "
                + "; ".join(problems)
            )
        return plan.recommendations()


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
