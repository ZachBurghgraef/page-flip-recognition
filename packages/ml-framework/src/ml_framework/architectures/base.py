"""The Architecture interface: a network family built for a given input shape.

The only contract the ML Framework sets is shape. An Architecture is built
from the per-example `input_shape` the Data Pipeline outputs and the
`num_outputs` the Project asks for, and maps (batch, *input_shape) to
(batch, num_outputs). It declares its `name`, the `unit` it accepts, the
`input_rank` it accepts, and its default `search_space`. `neural_network`
says whether it is one; every Architecture that builds a torch network is,
and cross-validation is not offered for training those (ADR 0007).

How it is trained (loss, optimizer, metrics) is not the Architecture's: the
Project injects `TrainingComponents`. Each set's metrics and loss are logged
every epoch as `<set>_<metric>`, for `train`, `val` and `test`.
"""

import abc
import inspect
import typing
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Self

import lightning as L
import torch
from torch import nn

from ml_framework.architectures.search_space import SearchSpace
from ml_framework.profile import Unit
from ml_framework.training.components import TrainingComponents

# Hyperparameters of the training or the data, not the network, that a Search
# Space may bound too. They are saved with the Architecture's own.
TRAINING_KEYS = frozenset({"learning_rate", "weight_decay", "batch_size"})

# The sets metrics are logged for, as `<set>_<metric>`.
SET_NAMES = ("train", "val", "test")

# The size of every axis of an Architecture's default example input.
EXAMPLE_SIZE = 16


class Architecture(L.LightningModule, abc.ABC):
    """A network family that accepts one input shape and gives `num_outputs`.

    A subclass sets the class attributes without defaults below and implements
    `build_network`, whose further keyword arguments are its own
    hyperparameters, such as depth and width. Every hyperparameter, the input
    shape included, is saved as a plain value, so `load_from_checkpoint`
    rebuilds the same network; pass `components=` to it to train further.
    """

    name: ClassVar[str]
    unit: ClassVar[Unit]
    input_rank: ClassVar[int]
    search_space: ClassVar[SearchSpace]
    training_keys: ClassVar[frozenset[str]] = TRAINING_KEYS
    # One example's shape for `example_input`; None gives EXAMPLE_SIZE along
    # every axis of `input_rank`. Set it only when that doesn't fit.
    example_input_shape: ClassVar[tuple[int, ...] | None] = None
    # Whether it is a neural network. Every Architecture that builds a torch
    # network is, so the default is True; an Experiment declaration refuses
    # cross-validation for one (ADR 0007). Only a classical model, which the
    # ML Framework doesn't support yet, would set it False.
    neural_network: ClassVar[bool] = True

    def __init__(
        self,
        input_shape: Sequence[int],
        num_outputs: int,
        components: TrainingComponents | None = None,
        **hyperparameters: Any,  # noqa: ANN401
    ) -> None:
        """Build the network for `input_shape`, giving `num_outputs` per example.

        Raise ValueError if `input_shape` is not of this Architecture's rank or
        the network does not map it to `num_outputs`, and TypeError for a
        hyperparameter it does not take. Without `components` the model can
        predict but not train.
        """
        super().__init__()
        unknown = set(hyperparameters) - self.accepted_hyperparameters()
        if unknown:
            msg = f"{type(self).__name__} takes no hyperparameters {sorted(unknown)}"
            raise TypeError(msg)
        shape = tuple(int(size) for size in input_shape)
        if len(shape) != self.input_rank:
            msg = (
                f"{type(self).__name__} takes inputs of rank {self.input_rank} "
                f"per example, got shape {shape}"
            )
            raise ValueError(msg)

        hyperparameters = {**self.network_defaults(), **hyperparameters}
        self.save_hyperparameters(
            {"input_shape": list(shape), "num_outputs": num_outputs, **hyperparameters}
        )
        own = {k: v for k, v in hyperparameters.items() if k not in self.training_keys}
        self.network = self.build_network(shape, num_outputs, **own)
        self._check_output_shape(shape, num_outputs)

        self.components = components
        if components is not None:
            for set_name in SET_NAMES:
                metrics = components.metrics.collection(set_name)
                setattr(self, f"{set_name}_metrics", metrics)

    @abc.abstractmethod
    def build_network(
        self,
        input_shape: tuple[int, ...],
        num_outputs: int,
        **hyperparameters: Any,  # noqa: ANN401
    ) -> nn.Module:
        """Return a network mapping (batch, *input_shape) to (batch, num_outputs).

        Declare each of the Architecture's own hyperparameters as a keyword
        argument with a default.
        """

    def _check_output_shape(self, shape: tuple[int, ...], num_outputs: int) -> None:
        """Run a blank batch of two through the network and check what comes out."""
        was_training = self.network.training
        self.network.eval()
        with torch.no_grad():
            out = self.network(torch.zeros(2, *shape))
        self.network.train(was_training)
        if tuple(out.shape) != (2, num_outputs):
            msg = (
                f"{type(self).__name__} maps input {shape} to {tuple(out.shape)[1:]} "
                f"per example, not ({num_outputs},)"
            )
            raise ValueError(msg)

    @classmethod
    def example_input(cls, batch_size: int = 2, *, seed: int = 0) -> torch.Tensor:
        """Return a small random float batch this Architecture must accept.

        Each example has `example_input_shape`, or EXAMPLE_SIZE along every
        axis of `input_rank`. The Architecture contract
        (`ml_framework.testing.architectures`) builds and runs the network on
        it, with no Data Pipeline. The same seed gives the same batch.
        """
        shape = cls.example_input_shape or (EXAMPLE_SIZE,) * cls.input_rank
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(batch_size, *shape, generator=generator)

    @classmethod
    def _network_parameters(cls) -> list[inspect.Parameter]:
        """Return `build_network`'s own hyperparameters, as the subclass declares."""
        fixed = inspect.signature(Architecture.build_network).parameters
        return [
            p
            for p in inspect.signature(cls.build_network).parameters.values()
            if p.name not in fixed
        ]

    @classmethod
    def network_defaults(cls) -> dict[str, Any]:
        """Return the defaults of the network's own hyperparameters."""
        return {
            p.name: p.default
            for p in cls._network_parameters()
            if p.default is not inspect.Parameter.empty
        }

    @classmethod
    def accepted_hyperparameters(cls) -> frozenset[str]:
        """Return the hyperparameters it takes: the network's and the training keys."""
        own = {p.name for p in cls._network_parameters()}
        return frozenset(own | cls.training_keys)

    @classmethod
    def required_declarations(cls) -> tuple[str, ...]:
        """Return the class attributes every Architecture must declare."""
        hints = vars(Architecture)["__annotations__"]
        return tuple(
            attribute
            for attribute, hint in hints.items()
            if typing.get_origin(hint) is ClassVar
            and not hasattr(Architecture, attribute)
        )

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], components: TrainingComponents | None = None
    ) -> Self:
        """Build from a Trial's config, ignoring keys that are not this one's.

        A Trial's config also holds settings for the trainer, such as
        `max_epochs`, which the Architecture does not take.
        """
        shape_arguments = {
            p.name
            for p in inspect.signature(Architecture.__init__).parameters.values()
            if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        } - {"self", "components"}
        names = shape_arguments | cls.accepted_hyperparameters()
        chosen = {k: v for k, v in config.items() if k in names}
        return cls(**chosen, components=components)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return the outputs for a batch, shaped (batch, num_outputs)."""
        return self.network(features)

    def _step(
        self, batch: tuple[torch.Tensor, torch.Tensor], set_name: str
    ) -> torch.Tensor:
        components = self._require_components()
        features, targets = batch
        outputs = self(features)
        loss = components.loss.compute(outputs, targets)
        metrics = getattr(self, f"{set_name}_metrics")
        metrics.update(*components.metrics.prepare(outputs, targets))
        on_bar = set_name == "val"
        self.log(
            f"{set_name}_loss", loss, on_step=False, on_epoch=True, prog_bar=on_bar
        )
        self.log_dict(metrics, on_step=False, on_epoch=True)
        return loss

    def _require_components(self) -> TrainingComponents:
        if self.components is None:
            msg = (
                f"{type(self).__name__} was built without TrainingComponents, so it "
                "can predict but not train or evaluate; pass components="
            )
            raise RuntimeError(msg)
        return self.components

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Return the loss for one batch, logging the training metrics."""
        return self._step(batch, "train")

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Log the validation metrics for one batch."""
        self._step(batch, "val")

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Log the Test set metrics for one batch."""
        self._step(batch, "test")

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Return the injected optimizer, given this Trial's hyperparameters."""
        components = self._require_components()
        return components.optimizer.make(self.parameters(), dict(self.hparams))
