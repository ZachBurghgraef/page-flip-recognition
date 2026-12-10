"""`check()`: run an Experiment declaration up to its first forward pass.

Before a Study spends hours training, `check` proves the declaration's pieces
fit together on real data: it loads the Dataset Variant, checks the
declaration against it, builds the Data Pipeline and the Architecture, and
passes one batch of the Training set forward. Nothing is trained or logged.
"""

import dataclasses
import pathlib
from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader

from ml_framework.experiments.declaration import ExperimentDeclaration
from ml_framework.profile import SetName
from ml_framework.project_store import ProjectStore
from ml_framework.variants import load_variant


class CheckError(RuntimeError):
    """A declaration's Data Pipeline, Architecture or batch failed `check`."""


@dataclasses.dataclass(frozen=True)
class CheckResult:
    """The shapes one real batch had on its way through the Experiment.

    `input_shape` is the Data Pipeline's per-example output, the shape the
    Architecture was built from; `batch_shape` and `output_shape` are the real
    batch's, in and out.
    """

    input_shape: tuple[int, ...]
    batch_shape: tuple[int, ...]
    output_shape: tuple[int, ...]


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
    Pipeline is built, then the Architecture with its default hyperparameters
    for the pipeline's output shape and `num_outputs`. One batch of up to
    `batch_size` Training set Items, read from the Item Store at
    `item_store_root` and labelled by their index in `classes`, runs through
    the training variant of the pipeline and the network. Raise `CheckError`,
    naming the step and the shapes, if any of that fails.
    """
    variant = load_variant(store, declaration.dataset_run_id)
    declaration.validate_variant(variant)

    try:
        built = declaration.data_pipeline.build().build()
    except ValueError as error:
        msg = f"Building the Data Pipeline failed: {error}"
        raise CheckError(msg) from error
    input_shape = built.output_shape.tensor_shape

    architecture = declaration.architecture_class()
    try:
        model = architecture(input_shape=input_shape, num_outputs=num_outputs)
    except (ValueError, RuntimeError) as error:
        msg = (
            f"Building Architecture {architecture.name!r} for the Data Pipeline's "
            f"output shape {input_shape} with {num_outputs} outputs failed: {error}"
        )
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
    batch_shape = tuple(features.shape)
    if batch_shape[1:] != input_shape:
        msg = (
            f"A real batch came out of the Data Pipeline as {batch_shape[1:]} per "
            f"example, not the {input_shape} it declared"
        )
        raise CheckError(msg)

    model.eval()
    try:
        with torch.no_grad():
            outputs = model(features)
    except RuntimeError as error:
        msg = (
            f"Architecture {architecture.name!r} failed on a real batch of shape "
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
