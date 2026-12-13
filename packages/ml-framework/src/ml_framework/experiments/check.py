"""`check()`: run an Experiment declaration up to its first forward pass.

Before a Study spends hours training, `check` proves the declaration's pieces
fit together on real data: it loads the Dataset Variant and checks the
declaration against it, then runs `smoke_check` on Items of its Training set.
`smoke_check` is the data-free core: it builds the Data Pipeline, runs the
given Items through it, builds the Architecture and passes the batch forward.
CI runs it on fixture Items. Nothing is trained or logged.
"""

import dataclasses
import pathlib
from collections.abc import Callable, Sequence
from typing import Any

import torch
from mlflow.exceptions import MlflowException

from ml_framework.architectures import Choice
from ml_framework.experiments.declaration import ExperimentDeclaration
from ml_framework.pipelines import BuiltPipeline
from ml_framework.profile import SetName
from ml_framework.project_store import ProjectStore
from ml_framework.variants import VariantStoreError, load_variant


class CheckError(RuntimeError):
    """A declaration's Data Pipeline, Architecture or batch failed `smoke_check`."""


@dataclasses.dataclass(frozen=True)
class CheckResult:
    """The shapes one batch had on its way through the Experiment.

    `input_shape` is the Data Pipeline's per-example output, the shape the
    Architecture was built from; `batch_shape` and `output_shape` are the
    batch's, in and out. `recommendations` is advice on the validation plan,
    such as a recommended `k` when cross-validation is declared (never for a
    neural network, ADR 0007); nothing enforces it.
    """

    input_shape: tuple[int, ...]
    batch_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    recommendations: tuple[str, ...] = ()


def _point_within(declaration: ExperimentDeclaration) -> dict[str, Any]:
    """Return one point inside the declaration's narrowed Search Space.

    Each hyperparameter takes a Choice's first option or a FloatRange's low
    end, so the network built is one the Study could build.
    """
    return {
        name: bound.options[0] if isinstance(bound, Choice) else bound.low
        for name, bound in declaration.resolved_search_space().items()
    }


# What building or running the Data Pipeline or the Architecture can raise.
_FAILURES = (ValueError, TypeError, RuntimeError, OSError)


def _built_pipeline(declaration: ExperimentDeclaration) -> BuiltPipeline:
    try:
        return declaration.data_pipeline.build().build()
    except _FAILURES as error:
        msg = f"Building the Data Pipeline failed: {error}"
        raise CheckError(msg) from error


def _batch(
    run: Callable[[pathlib.Path], torch.Tensor],
    items: Sequence[pathlib.Path],
    variant: str,
) -> torch.Tensor:
    try:
        return torch.stack([run(item) for item in items])
    except _FAILURES as error:
        msg = f"The Data Pipeline's {variant} variant failed on {list(items)}: {error}"
        raise CheckError(msg) from error


def smoke_check(
    declaration: ExperimentDeclaration,
    items: Sequence[pathlib.Path],
    *,
    num_outputs: int,
) -> CheckResult:
    """Pass the `items` through the declared Experiment; read no Dataset Variant.

    The Data Pipeline is built and the Items run through its training and
    evaluation variants. The Architecture is built for the pipeline's output
    shape and `num_outputs`, at one point inside the declaration's narrowed
    Search Space, and each batch passes forward. Raise `CheckError`, naming
    the step and the shapes, for any failure, since each is a defect of the
    declaration, its Data Pipeline or its Architecture. Return the training
    batch's shapes.
    """
    if not items:
        msg = "smoke_check needs at least one Item"
        raise CheckError(msg)
    built = _built_pipeline(declaration)
    input_shape = built.output_shape.tensor_shape
    batches = {
        "training": _batch(built.training, items, "training"),
        "evaluation": _batch(built.evaluation, items, "evaluation"),
    }
    for variant, batch in batches.items():
        if tuple(batch.shape[1:]) != input_shape:
            msg = (
                f"The Data Pipeline's {variant} variant gave {tuple(batch.shape[1:])} "
                f"per example, not the {input_shape} it declared"
            )
            raise CheckError(msg)

    architecture = declaration.architecture_class()
    point = _point_within(declaration)
    try:
        model = architecture(
            input_shape=input_shape, num_outputs=num_outputs, **point
        ).eval()
    except _FAILURES as error:
        msg = (
            f"Building Architecture {architecture.name!r} at {point} for the Data "
            f"Pipeline's output shape {input_shape} with {num_outputs} outputs "
            f"failed: {error}"
        )
        raise CheckError(msg) from error

    output_shapes = {}
    for variant, batch in batches.items():
        try:
            with torch.no_grad():
                outputs = model(batch)
        except _FAILURES as error:
            msg = (
                f"Architecture {architecture.name!r} failed on the {variant} batch "
                f"of shape {tuple(batch.shape)}: {error}"
            )
            raise CheckError(msg) from error
        output_shapes[variant] = tuple(outputs.shape)
        if output_shapes[variant] != (len(items), num_outputs):
            msg = (
                f"Architecture {architecture.name!r} mapped the {variant} batch of "
                f"{tuple(batch.shape)} to {output_shapes[variant]}, not "
                f"({len(items)}, {num_outputs})"
            )
            raise CheckError(msg)
    return CheckResult(
        input_shape=input_shape,
        batch_shape=tuple(batches["training"].shape),
        output_shape=output_shapes["training"],
    )


def check(  # noqa: PLR0913 - each argument is a Project's own choice
    declaration: ExperimentDeclaration,
    *,
    store: ProjectStore,
    item_store_root: pathlib.Path,
    classes: Sequence[str],
    num_outputs: int,
    batch_size: int = 2,
) -> CheckResult:
    """Run `smoke_check` on real Items of the declared Dataset Variant; train nothing.

    The Dataset Variant `declaration.dataset_run_id` is loaded from `store`
    (raising `VariantStoreError` unless it is a finalized variant there) and
    checked against the declaration (raising `VariantMismatchError`). Up to
    `batch_size` Items of its Training set, read from the Item Store at
    `item_store_root`, then go through `smoke_check`. Their labels must be
    among `classes`. Raise `CheckError` if the Training set is empty or
    `smoke_check` fails.
    """
    try:
        variant = load_variant(store, declaration.dataset_run_id)
    except MlflowException as error:
        msg = f"The Project store holds no run {declaration.dataset_run_id}: {error}"
        raise VariantStoreError(msg) from error
    recommendations = tuple(declaration.validate_variant(variant))

    dataset = variant.torch_dataset(
        SetName.TRAINING,
        item_store_root=item_store_root,
        pipeline=_built_pipeline(declaration).training,
        classes=classes,
    )
    if len(dataset) == 0:
        msg = f"The Training set of Dataset Variant {variant.spec.name!r} is empty"
        raise CheckError(msg)
    result = smoke_check(
        declaration, dataset.image_paths[:batch_size], num_outputs=num_outputs
    )
    return dataclasses.replace(result, recommendations=recommendations)
