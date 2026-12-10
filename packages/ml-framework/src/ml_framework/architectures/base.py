"""The Architecture interface and the training contract every Architecture shares.

An Architecture declares its `name`, the `unit` it accepts and its default
`search_space`, and builds its network from the Data Pipeline's output shape
plus hyperparameters. The training contract lives here, once: BCE-with-logits
loss, AdamW, and F1, accuracy, precision, recall and loss logged for training
and validation as `train_<metric>` and `val_<metric>`.
"""

import abc
import inspect
from collections.abc import Mapping
from typing import Any, ClassVar, Self

import lightning as L
import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
)

from ml_framework.architectures.search_space import SearchSpace
from ml_framework.pipelines import ImageShape
from ml_framework.profile import Unit

# The hyperparameters of the shared training contract, which every Architecture
# takes on top of its own network's.
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4

# The metrics logged for each stage, as `<stage>_<name>`. F1 is the primary one.
METRIC_NAMES = ("f1", "accuracy", "precision", "recall", "loss")


def plain_shape(input_shape: ImageShape | Mapping[str, int]) -> dict[str, int]:
    """Return an input shape as plain ints, the form a checkpoint stores it in."""
    if isinstance(input_shape, ImageShape):
        input_shape = {
            "height": input_shape.height,
            "width": input_shape.width,
            "channels": input_shape.channels,
        }
    return {key: int(input_shape[key]) for key in ("height", "width", "channels")}


def _metrics(stage: str) -> MetricCollection:
    return MetricCollection(
        {
            "f1": BinaryF1Score(),
            "accuracy": BinaryAccuracy(),
            "precision": BinaryPrecision(),
            "recall": BinaryRecall(),
        },
        prefix=f"{stage}_",
    )


class Architecture(L.LightningModule, abc.ABC):
    """A network family, trained under the shared contract for one binary label.

    A subclass sets the three class attributes and implements `build_network`,
    whose keyword arguments are its own hyperparameters, such as depth and width.
    Every hyperparameter, the input shape included, is saved as a plain value,
    so `load_from_checkpoint` rebuilds the same network.
    """

    name: ClassVar[str]
    unit: ClassVar[Unit]
    search_space: ClassVar[SearchSpace]

    def __init__(
        self,
        input_shape: ImageShape | Mapping[str, int],
        learning_rate: float = DEFAULT_LEARNING_RATE,
        weight_decay: float = DEFAULT_WEIGHT_DECAY,
        **hyperparameters: Any,  # noqa: ANN401
    ) -> None:
        """Build the network for `input_shape` from the given hyperparameters.

        A hyperparameter `build_network` does not take raises a TypeError.
        """
        super().__init__()
        unknown = set(hyperparameters) - self.hyperparameter_names()
        if unknown:
            msg = f"{type(self).__name__} takes no hyperparameters {sorted(unknown)}"
            raise TypeError(msg)
        shape = plain_shape(input_shape)
        network_hyperparameters = {**self.network_defaults(), **hyperparameters}
        self.save_hyperparameters(
            {
                "input_shape": shape,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                **network_hyperparameters,
            }
        )
        self.network = self.build_network(
            ImageShape(**shape), **network_hyperparameters
        )
        self.train_metrics = _metrics("train")
        self.val_metrics = _metrics("val")

    @abc.abstractmethod
    def build_network(
        self,
        input_shape: ImageShape,
        **hyperparameters: Any,  # noqa: ANN401
    ) -> nn.Module:
        """Return a network mapping (batch, channels, height, width) to (batch, 1).

        Its output is one logit per example. Declare each hyperparameter as a
        keyword argument with a default.
        """

    @classmethod
    def _network_parameters(cls) -> list[inspect.Parameter]:
        """Return `build_network`'s own hyperparameters (not self or input_shape)."""
        return list(inspect.signature(cls.build_network).parameters.values())[2:]

    @classmethod
    def network_defaults(cls) -> dict[str, Any]:
        """Return the defaults of `build_network`'s own hyperparameters."""
        return {
            p.name: p.default
            for p in cls._network_parameters()
            if p.default is not inspect.Parameter.empty
        }

    @classmethod
    def hyperparameter_names(cls) -> frozenset[str]:
        """Return the names the constructor takes, the input shape included."""
        own = [p.name for p in cls._network_parameters()]
        return frozenset({"input_shape", "learning_rate", "weight_decay", *own})

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Build from a run config, ignoring keys that are not this one's.

        A run config also holds settings for the data and the trainer, such as
        `batch_size`, which the Architecture does not take.
        """
        names = cls.hyperparameter_names()
        return cls(**{key: value for key, value in config.items() if key in names})

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return one logit per example in the batch, shaped (batch, 1)."""
        return self.network(features)

    def _shared_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        stage: str,
        metrics: MetricCollection,
    ) -> torch.Tensor:
        features, targets = batch
        logits = self(features)
        targets = targets.float().view_as(logits)
        loss = F.binary_cross_entropy_with_logits(logits, targets)

        metrics(torch.sigmoid(logits), targets.int())
        on_bar = stage == "val"
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, prog_bar=on_bar)
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=on_bar)
        return loss

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Return the training loss for one batch, logging the training metrics."""
        return self._shared_step(batch, "train", self.train_metrics)

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Log the validation metrics for one batch."""
        self._shared_step(batch, "val", self.val_metrics)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Return AdamW with the saved learning rate and weight decay."""
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
