"""`check()`: run an Experiment declaration up to its first forward pass.

Before a Study spends hours training, `check` proves the declaration's pieces
fit together on real data: it loads the Dataset Variant, checks the
declaration against it, builds the Data Pipeline and the Architecture, and
passes one batch of the Training set forward. Nothing is trained or logged.
`pass_forward` is that last step alone, for a batch from anywhere, such as
fixture Items in CI.
"""

import dataclasses
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from mlflow.exceptions import MlflowException
from torch.utils.data import DataLoader

from ml_framework.architectures import Architecture, Choice
from ml_framework.experiments.declaration import ExperimentDeclaration
from ml_framework.profile import SetName
from ml_framework.project_store import ProjectStore
from ml_framework.variants import VariantStoreError, load_variant


class CheckError(RuntimeError):
    """A declaration's Data Pipeline, Architecture or batch failed `check`."""


@dataclasses.dataclass(frozen=True)
class CheckResult:
    """The shapes one real batch had on its way through the Experiment.

    `input_shape` is the Data Pipeline's per-example output, the shape the
    Architecture was built from; `batch_shape` and `output_shape` are the real
    batch's, in and out. `recommendations` is advice on the validation plan,
    such as a recommended `k`; nothing enforces it.
    """

    input_shape: tuple[int, ...]
    batch_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    recommendations: tuple[str, ...] = ()


def _within_narrowed_bounds(
    declaration: ExperimentDeclaration, architecture: type[Architecture]
) -> dict[str, Any]:
    """Return a value for each network hyperparameter the declaration narrows.

    A default the narrowed bounds leave out is a network the Study never
    builds, so `check` builds one it does: a Choice's first option, or a
    FloatRange's low end.
    """
    own = architecture.network_defaults()
    return {
        name: bound.options[0] if isinstance(bound, Choice) else bound.low
        for name, bound in declaration.resolved_search_space().items()
        if name in own and name in declaration.search_space
    }


def pass_forward(
    architecture: type[Architecture],
    features: torch.Tensor,
    *,
    input_shape: tuple[int, ...],
    num_outputs: int,
    hyperparameters: Mapping[str, Any] | None = None,
) -> CheckResult:
    """Build `architecture` for `input_shape` and pass the batch `features` forward.

    The network is built for a Data Pipeline's per-example `input_shape` and
    `num_outputs`, with its default hyperparameters except those given. The
    batch must hold examples of `input_shape`, and must come out as
    (batch, num_outputs). Raise `CheckError`, naming the Architecture and the
    shapes, if building, the batch or its outputs fail that. `check` uses it
    on a real batch; tests use it on fixture Items, with no Dataset Variant.
    """
    try:
        model = architecture(
            input_shape=input_shape,
            num_outputs=num_outputs,
            **(hyperparameters or {}),
        )
    except (ValueError, RuntimeError) as error:
        msg = (
            f"Building Architecture {architecture.name!r} for the Data Pipeline's "
            f"output shape {input_shape} with {num_outputs} outputs failed: {error}"
        )
        raise CheckError(msg) from error

    batch_shape = tuple(features.shape)
    if batch_shape[1:] != input_shape:
        msg = (
            f"A batch came out of the Data Pipeline as {batch_shape[1:]} per "
            f"example, not the {input_shape} it declared"
        )
        raise CheckError(msg)

    model.eval()
    try:
        with torch.no_grad():
            outputs = model(features)
    except RuntimeError as error:
        msg = (
            f"Architecture {architecture.name!r} failed on a batch of shape "
            f"{batch_shape}: {error}"
        )
        raise CheckError(msg) from error
    output_shape = tuple(outputs.shape)
    if output_shape != (batch_shape[0], num_outputs):
        msg = (
            f"Architecture {architecture.name!r} mapped a batch of {batch_shape} to "
            f"{output_shape}, not ({batch_shape[0]}, {num_outputs})"
        )
        raise CheckError(msg)
    return CheckResult(
        input_shape=input_shape, batch_shape=batch_shape, output_shape=output_shape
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
    """Pass one real batch of the declared Experiment forward; train nothing.

    The Dataset Variant `declaration.dataset_run_id` is loaded from `store`
    (raising `VariantStoreError` unless it is a finalized variant there) and
    checked against the declaration (raising `VariantMismatchError`). The Data
    Pipeline is built, then the Architecture for the pipeline's output shape
    and `num_outputs`: with its default hyperparameters, except that each
    one the declaration narrows takes a value its narrowed bounds allow. One
    batch of up to `batch_size` Training set Items, read from the Item Store
    at `item_store_root` and labelled by their index in `classes`, runs
    through the training variant of the pipeline and the network. Raise
    `CheckError`, naming the step and the shapes, if any of that fails.
    """
    try:
        variant = load_variant(store, declaration.dataset_run_id)
    except MlflowException as error:
        msg = f"The Project store holds no run {declaration.dataset_run_id}: {error}"
        raise VariantStoreError(msg) from error
    recommendations = tuple(declaration.validate_variant(variant))

    try:
        built = declaration.data_pipeline.build().build()
    except ValueError as error:
        msg = f"Building the Data Pipeline failed: {error}"
        raise CheckError(msg) from error

    dataset = variant.torch_dataset(
        SetName.TRAINING,
        item_store_root=item_store_root,
        pipeline=built.training,
        classes=classes,
    )
    if len(dataset) == 0:
        msg = f"The Training set of Dataset Variant {variant.spec.name!r} is empty"
        raise CheckError(msg)
    features, _labels = next(iter(DataLoader(dataset, batch_size=batch_size)))

    architecture = declaration.architecture_class()
    result = pass_forward(
        architecture,
        features,
        input_shape=built.output_shape.tensor_shape,
        num_outputs=num_outputs,
        hyperparameters=_within_narrowed_bounds(declaration, architecture),
    )
    return dataclasses.replace(result, recommendations=recommendations)
