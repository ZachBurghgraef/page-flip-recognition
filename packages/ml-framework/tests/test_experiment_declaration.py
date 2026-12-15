"""Experiment declarations (ADR 0004): parsed with no data, checked against a variant.

Parsing rejects a bad choice or a missing field; the checks only a Dataset
Variant can answer (Unit, finalized, Split Strategy) run in `validate_variant`,
here on noise variants finalized into a temporary store.
"""

import json
import pathlib
from fractions import Fraction
from typing import Any, Literal

import pandas as pd
import pytest
from pydantic import ValidationError
from torch import nn

from ml_framework.architectures import (
    ARCHITECTURES,
    Architecture,
    Choice,
    FloatRange,
    SearchSpace,
    load_architectures,
)
from ml_framework.experiments import (
    AugmentationStage,
    ChoiceBounds,
    CrossValidation,
    DataPipelineDeclaration,
    ExperimentDeclaration,
    FloatRangeBounds,
    GrayscaleStage,
    ImageSourceStage,
    NormalizeStage,
    ResizeStage,
    StudySettings,
    TrainingSettings,
    VariantMismatchError,
    architecture_choice,
    load_declaration,
    metric_choice,
)
from ml_framework.item_store import store_item
from ml_framework.profile import SetName, SplitStrategy, Unit
from ml_framework.project_store import ProjectStore
from ml_framework.testing import write_noise_images
from ml_framework.training.components import (
    BINARY_CLASSIFICATION_METRICS,
    binary_classification_metrics,
)
from ml_framework.variants import DatasetVariant, VariantSpec

RUN_ID = "0123456789abcdef0123456789abcdef"
SEVENTY_TEN_TWENTY = SplitStrategy(
    name="70/10/20",
    shares={
        SetName.TRAINING: Fraction(7, 10),
        SetName.VALIDATION: Fraction(1, 10),
        SetName.TEST: Fraction(2, 10),
    },
)
FIVE_FOLDS = SplitStrategy.cross_validation(
    "cross-validation", test=Fraction(1, 5), folds=5
)
TRAINING_AND_TEST = SplitStrategy(
    name="80/20",
    shares={SetName.TRAINING: Fraction(4, 5), SetName.TEST: Fraction(1, 5)},
)

NO_TEST = SplitStrategy(
    name="80/20/0",
    shares={SetName.TRAINING: Fraction(4, 5), SetName.VALIDATION: Fraction(1, 5)},
)

ArchitectureName = architecture_choice(load_architectures())
MetricName = metric_choice(binary_classification_metrics())


class DemoStudy(StudySettings):
    """How a Project narrows the Study's metrics to its metric set's."""

    objective: MetricName  # type: ignore[valid-type]
    additional_metrics: tuple[MetricName, ...] = ()  # type: ignore[valid-type]


class DemoExperiment(ExperimentDeclaration):
    """How a Project narrows the declaration: its name, Architectures and metrics."""

    project: Literal["demo"] = "demo"
    architecture: ArchitectureName  # type: ignore[valid-type]
    study: DemoStudy


class GroupNet(Architecture):
    """Takes a whole Group as one example."""

    name = "test_group_net"
    unit = Unit.GROUP
    input_rank = 3
    search_space = SearchSpace(learning_rate=FloatRange(1e-4, 1e-2, log=True))

    def build_network(
        self, input_shape: tuple[int, ...], num_outputs: int
    ) -> nn.Module:
        """Return a flatten and one linear layer."""
        channels, height, width = input_shape
        return nn.Sequential(
            nn.Flatten(), nn.Linear(channels * height * width, num_outputs)
        )


def _pipeline() -> DataPipelineDeclaration:
    return DataPipelineDeclaration(
        stages=(
            ImageSourceStage(),
            GrayscaleStage(),
            ResizeStage(height=32, width=32),
            AugmentationStage(transform="Rotate", params={"limit": 90, "p": 0.5}),
            AugmentationStage(transform="HorizontalFlip", params={"p": 0.5}),
            NormalizeStage(mean=0.5, std=0.5),
        )
    )


def _fields(**overrides: Any) -> dict[str, Any]:  # noqa: ANN401
    return {
        "name": "grouped-baseline",
        "dataset_run_id": RUN_ID,
        "data_pipeline": _pipeline(),
        "architecture": "baseline_cnn",
        "study": DemoStudy(n_trials=3, objective="f1", direction="maximize"),
        "cross_validation": None,
        "training": TrainingSettings(max_epochs=5, early_stopping_patience=2),
    } | overrides


def _declare(**overrides: Any) -> DemoExperiment:  # noqa: ANN401
    return DemoExperiment(**_fields(**overrides))


def _declare_on_base(**overrides: Any) -> ExperimentDeclaration:  # noqa: ANN401
    """Declare on the base, for an Architecture registered after DemoExperiment."""
    return ExperimentDeclaration(project="demo", **_fields(**overrides))


def _errors(error: pytest.ExceptionInfo[ValidationError]) -> str:
    return str(error.value)


# --- Parsing -------------------------------------------------------------------


def test_a_declaration_holds_the_issues_settings() -> None:
    """Lag checkpoints every 15 epochs, pruned ones kept, check on."""
    declaration = _declare()

    assert declaration.project == "demo"
    assert declaration.architecture == ArchitectureName("baseline_cnn")
    assert declaration.architecture_class() is ARCHITECTURES["baseline_cnn"]
    assert declaration.training.lag_every_epochs == 15  # noqa: PLR2004
    assert declaration.training.keep_pruned_checkpoints is True
    assert declaration.check is True


def test_a_declaration_round_trips_through_json() -> None:
    """`model_validate_json(model_dump_json(x)) == x`, narrowed Search Space too."""
    declaration = _declare(
        search_space={
            "hidden_size": ChoiceBounds(options=(32, 64)),
            "learning_rate": FloatRangeBounds(low=1e-4, high=1e-3, log=True),
        },
        check=False,
    )

    assert DemoExperiment.model_validate_json(declaration.model_dump_json()) == (
        declaration
    )


def test_the_json_schema_lists_the_choices() -> None:
    """The schema exports, and names every Architecture and stage to choose from."""
    schema = DemoExperiment.model_json_schema()
    text = json.dumps(schema)

    assert schema["$defs"]["ArchitectureName"]["enum"] == sorted(ARCHITECTURES)
    for stage in ("image_source", "grayscale", "resize", "normalize", "augmentation"):
        assert f'"{stage}"' in text
    assert "HorizontalFlip" in schema["$defs"]["AugmentationTransform"]["enum"]
    assert set(schema["required"]) >= {"cross_validation", "study", "training"}


def test_cross_validation_defaults_to_five_folds(classical_stand_in: str) -> None:
    """`k` is the person's choice; left out, it is 5."""
    declaration = ExperimentDeclaration.model_validate(
        {
            **_declare_on_base(architecture=classical_stand_in).model_dump(),
            "cross_validation": {},
        }
    )

    assert declaration.cross_validation == CrossValidation(k=5)


@pytest.mark.parametrize("architecture", sorted(ARCHITECTURES))
def test_cross_validation_is_refused_for_every_architecture(architecture: str) -> None:
    """Every Architecture is a neural network, and none is offered it (ADR 0007)."""
    assert ARCHITECTURES[architecture].neural_network is True
    with pytest.raises(ValidationError) as error:
        _declare(architecture=architecture, cross_validation=CrossValidation(k=5))

    assert (
        "Cross-validation is not offered for training a neural network, and "
        f"Architecture {architecture!r} is one"
    ) in _errors(error)
    assert "declare cross_validation=None" in _errors(error)
    assert "ADR 0007" in _errors(error)


def test_cross_validation_is_refused_when_a_declaration_is_parsed() -> None:
    """From JSON, as an API would send it: refused before any data is read."""
    sent = json.loads(_declare().model_dump_json()) | {"cross_validation": {"k": 3}}

    with pytest.raises(ValidationError, match="not offered for training a neural"):
        DemoExperiment.model_validate_json(json.dumps(sent))


def test_cross_validation_is_declared_for_an_architecture_that_is_no_network(
    classical_stand_in: str,
) -> None:
    """The refusal is the Architecture's `neural_network`, nothing else."""
    declaration = _declare_on_base(
        architecture=classical_stand_in, cross_validation=CrossValidation(k=3)
    )

    parsed = ExperimentDeclaration.model_validate_json(declaration.model_dump_json())
    assert parsed.cross_validation == CrossValidation(k=3)


@pytest.mark.parametrize(
    ("objective", "direction", "additional"),
    [
        ("f1", "maximize", ("accuracy", "precision", "recall")),
        ("accuracy", "maximize", ()),
        ("precision", "maximize", ("recall",)),
        ("loss", "minimize", ("f1",)),
    ],
)
def test_the_study_objective_and_direction_are_choices(
    objective: str, direction: str, additional: tuple[str, ...]
) -> None:
    """Any metric of the Project's metric set, or the loss, either direction."""
    study = DemoStudy(
        n_trials=1,
        objective=objective,
        direction=direction,
        additional_metrics=additional,
    )

    assert (study.objective, study.direction) == (objective, direction)
    assert tuple(study.additional_metrics) == additional


def test_the_metric_choices_are_the_metric_sets() -> None:
    """`metric_choice` offers the loss and every metric the set logs."""
    assert sorted(MetricName) == sorted(["loss", *BINARY_CLASSIFICATION_METRICS])


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"objective": "fame", "direction": "maximize"}, "objective"),
        ({"objective": "f1", "direction": "upward"}, "direction"),
        ({"objective": "f1"}, "direction"),
        (
            {"objective": "f1", "direction": "maximize", "additional_metrics": ["x"]},
            "additional_metrics",
        ),
    ],
)
def test_a_study_metric_outside_the_metric_set_is_rejected(
    fields: dict[str, Any], problem: str
) -> None:
    """The direction must be chosen; metrics must be the metric set's."""
    with pytest.raises(ValidationError, match=problem):
        DemoStudy(n_trials=1, **fields)


def test_cross_validation_needs_at_least_two_folds() -> None:
    """One fold is no cross-validation."""
    with pytest.raises(ValidationError, match="greater than or equal to 2"):
        CrossValidation(k=1)


def test_the_cross_validation_choice_must_be_made() -> None:
    """None is a choice a person writes; leaving it out is not."""
    fields = _fields()
    del fields["cross_validation"]

    with pytest.raises(ValidationError, match="cross_validation"):
        DemoExperiment(**fields)


def test_an_unregistered_architecture_is_rejected() -> None:
    """The enum lists the registered names, and the editor offers them."""
    with pytest.raises(ValidationError, match="baseline_cnn"):
        _declare(architecture="resnet_9000")


def test_the_base_declaration_also_rejects_an_unregistered_architecture() -> None:
    """Without a Project's enum, the registry still decides."""
    with pytest.raises(ValidationError, match="No Architecture is registered"):
        ExperimentDeclaration(project="demo", **_fields(architecture="resnet_9000"))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dataset_run_id", "not-a-run"),
        ("name", ""),
        ("study", {"n_trials": 0}),
        ("training", {"max_epochs": 0, "early_stopping_patience": 1}),
        ("typo_field", 1),
    ],
)
def test_bad_values_are_rejected(field: str, value: object) -> None:
    """A malformed run ID, an empty name, no Trials or epochs, an unknown field."""
    with pytest.raises(ValidationError, match=field):
        DemoExperiment.model_validate({**_declare().model_dump(), field: value})


def test_a_data_pipeline_must_start_with_its_source() -> None:
    """The stage order is checked as it is declared."""
    with pytest.raises(ValidationError, match="must start with its SOURCE"):
        DataPipelineDeclaration(stages=(GrayscaleStage(), ImageSourceStage()))


def test_an_augmentation_with_an_unknown_param_is_rejected() -> None:
    """Albumentations only warns; the declaration refuses."""
    with pytest.raises(ValidationError, match=r"takes no params \['limt'\]"):
        AugmentationStage(transform="Rotate", params={"limt": 90})


def test_an_augmentation_with_a_bad_param_value_is_rejected() -> None:
    """The transform is built as it is declared."""
    with pytest.raises(ValidationError, match="can't be built"):
        AugmentationStage(transform="Rotate", params={"limit": "wide"})


def test_an_unknown_transform_is_rejected() -> None:
    """Transforms are an enum of Albumentations' own."""
    with pytest.raises(ValidationError, match="transform"):
        AugmentationStage(transform="Wobble")


def test_the_declared_pipeline_builds_the_framework_stages() -> None:
    """The stages, in order, with the declared params."""
    pipeline = _pipeline().build()

    assert [stage["name"] for stage in pipeline.description()["stages"]] == [
        "image_source",
        "grayscale",
        "resize",
        "Rotate",
        "HorizontalFlip",
        "normalize",
    ]
    assert pipeline.build().output_shape.tensor_shape == (1, 32, 32)


def test_a_search_space_narrowing_replaces_the_default_bounds() -> None:
    """Only the narrowed hyperparameters change."""
    declaration = _declare(
        search_space={
            "hidden_size": ChoiceBounds(options=(64,)),
            "dropout_rate": ChoiceBounds(options=(0.25, 0.5)),
            "learning_rate": FloatRangeBounds(low=1e-4, high=1e-3, log=True),
        }
    )
    space = declaration.resolved_search_space()
    default = ARCHITECTURES["baseline_cnn"].search_space

    assert space["hidden_size"] == Choice([64])
    assert space["dropout_rate"] == Choice([0.25, 0.5])
    assert space["learning_rate"] == FloatRange(1e-4, 1e-3, log=True)
    assert space["batch_size"] == default["batch_size"]


@pytest.mark.parametrize(
    ("search_space", "problem"),
    [
        ({"depth": ChoiceBounds(options=(2,))}, "depth is not in"),
        ({"hidden_size": ChoiceBounds(options=(48,))}, r"options \[48\] are not"),
        (
            {"learning_rate": FloatRangeBounds(low=1e-6, high=1e-3, log=True)},
            "is not within the default",
        ),
        (
            {"learning_rate": FloatRangeBounds(low=1e-4, high=1e-3)},
            "keeps the default's log=True",
        ),
        (
            {"hidden_size": FloatRangeBounds(low=32, high=64)},
            "is a Choice",
        ),
        (
            {"dropout_rate": ChoiceBounds(options=(0.9,))},
            "not numbers within the default",
        ),
        (
            {"dropout_rate": FloatRangeBounds(low=0.5, high=0.3)},
            "low < high",
        ),
    ],
)
def test_a_search_space_may_only_narrow_the_default(
    search_space: dict[str, Any], problem: str
) -> None:
    """Widening, retyping or naming an unknown hyperparameter is rejected."""
    with pytest.raises(ValidationError, match=problem):
        _declare(search_space=search_space)


def test_load_declaration_runs_the_file(tmp_path: pathlib.Path) -> None:
    """A declaration file binds its Experiment to EXPERIMENT."""
    path = tmp_path / "declared.py"
    declared = _declare().model_dump_json()
    path.write_text(
        "from ml_framework.experiments import ExperimentDeclaration\n"
        f"EXPERIMENT = ExperimentDeclaration.model_validate_json({declared!r})\n"
    )

    assert load_declaration(path).name == "grouped-baseline"


def test_load_declaration_refuses_a_file_without_one(tmp_path: pathlib.Path) -> None:
    """A file that binds nothing names what is missing."""
    path = tmp_path / "empty.py"
    path.write_text("EXPERIMENT = 3\n")

    with pytest.raises(TypeError, match="EXPERIMENT"):
        load_declaration(path)


# --- Against the Dataset Variant ------------------------------------------------


@pytest.fixture(scope="module")
def variants(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, DatasetVariant]:
    """Finalize, into one temporary store, a variant per Unit and Split Strategy.

    Twenty Groups of three noise images, alternating labels.
    """
    root = tmp_path_factory.mktemp("variants")
    item_store = root / "item-store"
    paths = write_noise_images(
        root / "received", [f"g{g:02d}/{i}.jpg" for g in range(20) for i in range(3)]
    )
    manifest = pd.DataFrame(
        [
            {
                "file_hash": store_item(path, item_store),
                "label": "a" if int(path.parent.name[1:]) % 2 == 0 else "b",
                "group": path.parent.name,
                "wave": "late" if path.stem == "0" else "early",
            }
            for path in paths
        ]
    )
    store = ProjectStore(root / "project")
    specs = {
        "70/10/20": (Unit.ITEM, SEVENTY_TEN_TWENTY),
        "five-folds": (Unit.ITEM, FIVE_FOLDS),
        "80/20": (Unit.ITEM, TRAINING_AND_TEST),
        "group": (Unit.GROUP, SEVENTY_TEN_TWENTY),
    }
    finalized = {}
    for key, (unit, strategy) in specs.items():
        variant = DatasetVariant(
            manifest, VariantSpec(name=key, unit=unit, strategy=strategy, seed=0)
        )
        variant.finalize(store, item_store)
        finalized[key] = variant
    # As finalized before variants refused a Split with no Test set, and one
    # whose Holdout left a Test share ignored.
    older = {
        "no-test": {"strategy": NO_TEST, "holdout": None},
        "holdout-and-share": {"strategy": SEVENTY_TEN_TWENTY, "holdout": ("late",)},
    }
    for key, fields in older.items():
        spec = VariantSpec.from_store(
            {"name": key, "unit": Unit.ITEM, "seed": 0, "allow_leaking": True} | fields
        )
        old = DatasetVariant(manifest, spec)
        old.finalize(store, item_store)
        finalized[key] = old
    finalized["draft"] = DatasetVariant(
        manifest,
        VariantSpec(name="draft", unit=Unit.GROUP, strategy=SEVENTY_TEN_TWENTY, seed=0),
    )
    return finalized


def _declare_for(
    variant: DatasetVariant,
    **overrides: Any,  # noqa: ANN401
) -> DemoExperiment:
    return _declare(dataset_run_id=variant.run_id or RUN_ID, **overrides)


def test_a_fitting_variant_passes(variants: dict[str, DatasetVariant]) -> None:
    """Finalized, the same run, the same Unit, a Validation set and no CV."""
    _declare_for(variants["70/10/20"]).validate_variant(variants["70/10/20"])


def test_a_draft_variant_is_rejected(variants: dict[str, DatasetVariant]) -> None:
    """Only a finalized Dataset Variant feeds an Experiment."""
    with pytest.raises(VariantMismatchError, match="'draft' is a draft"):
        _declare().validate_variant(variants["draft"])


def test_another_run_is_rejected(variants: dict[str, DatasetVariant]) -> None:
    """The variant checked must be the one the declaration names."""
    with pytest.raises(VariantMismatchError, match=f"names run {RUN_ID}"):
        _declare().validate_variant(variants["70/10/20"])


def test_the_wrong_unit_is_rejected(
    variants: dict[str, DatasetVariant], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An Item-unit Architecture can't take a Group-unit variant, nor the reverse."""
    group = variants["group"]
    with pytest.raises(
        VariantMismatchError,
        match="'baseline_cnn' takes the item Unit, but Dataset Variant 'group' "
        "has the group Unit",
    ):
        _declare_for(group).validate_variant(group)

    # Registered after DemoExperiment's enum was built: declare it on the base.
    monkeypatch.setitem(ARCHITECTURES, GroupNet.name, GroupNet)

    def group_net(variant: DatasetVariant) -> ExperimentDeclaration:
        fields = _fields(dataset_run_id=variant.run_id, architecture=GroupNet.name)
        return ExperimentDeclaration(project="demo", **fields)

    group_net(group).validate_variant(group)
    items = variants["70/10/20"]
    with pytest.raises(VariantMismatchError, match="takes the group Unit"):
        group_net(items).validate_variant(items)


def test_every_problem_is_listed_at_once(variants: dict[str, DatasetVariant]) -> None:
    """A draft of the wrong Unit names both."""
    with pytest.raises(VariantMismatchError) as error:
        _declare().validate_variant(variants["draft"])

    assert "is a draft" in str(error.value)
    assert "takes the item Unit" in str(error.value)


@pytest.mark.parametrize(
    ("variant", "k", "recommendations"),
    [
        ("70/10/20", None, []),
        ("70/10/20", 8, []),
        ("70/10/20", 5, ["k=8 would fold Training:Validation as Split Strategy"]),
        ("five-folds", 5, []),
        ("five-folds", None, []),
        ("five-folds", 3, ["k=5 would fold"]),
        ("80/20", 3, ["k=5 would fold"]),
        ("80/20", 5, []),
    ],
)
def test_any_k_runs_and_a_mismatched_one_is_only_advised(
    variants: dict[str, DatasetVariant],
    variant: str,
    k: int | None,
    recommendations: list[str],
    classical_stand_in: str,
) -> None:
    """The person chooses k; the recommended k only comes back as advice.

    On the classical stand-in: no neural network is offered cross-validation.
    """
    declaration = _declare_on_base(
        dataset_run_id=variants[variant].run_id,
        architecture=classical_stand_in,
        cross_validation=None if k is None else CrossValidation(k=k),
    )

    advice = declaration.validate_variant(variants[variant])

    assert len(advice) == len(recommendations)
    for given, expected in zip(advice, recommendations, strict=True):
        assert given.startswith(expected)


def test_no_validation_set_and_no_cross_validation_is_rejected(
    variants: dict[str, DatasetVariant],
) -> None:
    """Nothing would drive early stopping or score a Trial: it can't run."""
    with pytest.raises(VariantMismatchError, match="has no Validation set"):
        _declare_for(variants["80/20"]).validate_variant(variants["80/20"])


def test_an_older_variant_with_no_test_set_is_rejected(
    variants: dict[str, DatasetVariant],
) -> None:
    """It loads, but no Experiment can run on it: no Test set scores a Candidate."""
    no_test = variants["no-test"]

    with pytest.raises(VariantMismatchError, match="'80/20/0' has no Test share"):
        _declare_for(no_test).validate_variant(no_test)


def test_an_older_variant_with_a_holdout_and_a_test_share_is_rejected(
    variants: dict[str, DatasetVariant],
) -> None:
    """Its Test share was silently ignored; no Experiment runs on it now."""
    old = variants["holdout-and-share"]

    with pytest.raises(VariantMismatchError, match=r"but the Holdout \['late'\]"):
        _declare_for(old).validate_variant(old)
