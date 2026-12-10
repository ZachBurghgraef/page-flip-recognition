"""Training Components: the loss, optimizer and metric set a Project injects.

The ML Framework does not choose how an Architecture is trained. A Project
passes a `TrainingComponents` of its choosing. Each piece is described as JSON
(name, version, params) and hashed, like a Data Pipeline, so runs can record
which loss, optimizer and metric set they used and be compared on them.

The factories here (`bce_with_logits`, `adamw`, `binary_classification_metrics`)
are reusable options for a Project to pick, never defaults.
"""

import dataclasses
import functools
import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torchmetrics import Metric, MetricCollection
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryCohenKappa,
    BinaryF1Score,
    BinaryMatthewsCorrCoef,
    BinaryNegativePredictiveValue,
    BinaryPrecision,
    BinaryRecall,
    BinarySpecificity,
    BinaryStatScores,
)

Batch = tuple[torch.Tensor, torch.Tensor]


def _hash(description: Mapping[str, object]) -> str:
    """Return the SHA-256 of a description's canonical JSON."""
    canonical = json.dumps(description, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclasses.dataclass(frozen=True)
class _Described:
    """A named, versioned piece whose params describe it as JSON."""

    name: str
    version: int
    params: Mapping[str, object]

    def __post_init__(self) -> None:
        """Refuse params that are not JSON, since the description and hash are."""
        try:
            json.dumps(dict(self.params))
        except (TypeError, ValueError) as error:
            msg = f"{self.name} params {self.params!r} are not JSON: {error}"
            raise TypeError(msg) from error

    def description(self) -> dict[str, object]:
        """Return the name, version and params as JSON."""
        return {"name": self.name, "version": self.version, "params": dict(self.params)}

    def hash(self) -> str:
        """Return the SHA-256 of the description: equal only for equal declarations."""
        return _hash(self.description())


@dataclasses.dataclass(frozen=True)
class Loss(_Described):
    """`compute(outputs, targets)` returns the loss to minimise for one batch."""

    compute: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = dataclasses.field(
        compare=False, kw_only=True
    )


@dataclasses.dataclass(frozen=True)
class OptimizerFactory(_Described):
    """`make(parameters, hyperparameters)` returns the optimizer for one Trial.

    `hyperparameters` are the Trial's, such as a learning rate drawn from the
    Search Space; `params` hold the fixed settings and the fallbacks.
    """

    make: Callable[
        [Iterable[torch.nn.Parameter], Mapping[str, Any]], torch.optim.Optimizer
    ] = dataclasses.field(compare=False, kw_only=True)


@dataclasses.dataclass(frozen=True)
class MetricSet(_Described):
    """The metrics logged for each set, as `<set>_<metric>`, besides the loss.

    `make()` returns fresh metrics by name; `prepare(outputs, targets)` turns a
    batch's outputs and targets into what they are updated with.
    """

    make: Callable[[], Mapping[str, Metric]] = dataclasses.field(
        compare=False, kw_only=True
    )
    prepare: Callable[[torch.Tensor, torch.Tensor], Batch] = dataclasses.field(
        compare=False, kw_only=True
    )

    def collection(self, set_name: str) -> MetricCollection:
        """Return fresh metrics for one set, each logged as `<set_name>_<metric>`."""
        return MetricCollection(dict(self.make()), prefix=f"{set_name}_")


@dataclasses.dataclass(frozen=True)
class TrainingComponents:
    """The loss, optimizer and metric set one Trial is trained with."""

    loss: Loss
    optimizer: OptimizerFactory
    metrics: MetricSet

    def description(self) -> dict[str, object]:
        """Return each component's description, by role."""
        return {
            field.name: getattr(self, field.name).description()
            for field in dataclasses.fields(self)
        }

    def hash(self) -> str:
        """Return the SHA-256 of the description."""
        return _hash(self.description())


# --- Reusable options ---------------------------------------------------------


def _bce_with_logits(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(outputs, targets.float().view_as(outputs))


def bce_with_logits() -> Loss:
    """Return binary cross-entropy on one logit per example."""
    return Loss(name="bce_with_logits", version=1, params={}, compute=_bce_with_logits)


def _make_adamw(
    parameters: Iterable[torch.nn.Parameter],
    hyperparameters: Mapping[str, Any],
    *,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        parameters,
        lr=hyperparameters.get("learning_rate", learning_rate),
        weight_decay=hyperparameters.get("weight_decay", weight_decay),
    )


def adamw(learning_rate: float = 1e-3, weight_decay: float = 1e-4) -> OptimizerFactory:
    """Return AdamW, taking `learning_rate` and `weight_decay` from the Trial.

    The arguments are the fallbacks for a Trial that does not set them.
    """
    params = {"learning_rate": learning_rate, "weight_decay": weight_decay}
    return OptimizerFactory(
        name="adamw",
        version=1,
        params=params,
        make=functools.partial(_make_adamw, **params),
    )


class _BinaryCount(BinaryStatScores):
    """One count of the confusion matrix: tp, fp, tn or fn."""

    _COUNTS = ("tp", "fp", "tn", "fn")  # BinaryStatScores.compute()'s order

    def __init__(self, count: str, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(**kwargs)
        self._index = self._COUNTS.index(count)

    def compute(self) -> torch.Tensor:
        return super().compute()[self._index].float()


class _BinaryBalancedAccuracy(BinaryStatScores):
    """The mean of recall (sensitivity) and specificity."""

    def compute(self) -> torch.Tensor:
        tp, fp, tn, fn, _ = super().compute().float()
        recall = tp / (tp + fn) if tp + fn else tp.new_tensor(0.0)
        specificity = tn / (tn + fp) if tn + fp else tn.new_tensor(0.0)
        return (recall + specificity) / 2


def _binary_metrics(threshold: float) -> dict[str, Metric]:
    at = {"threshold": threshold}
    return {
        "f1": BinaryF1Score(**at),
        "accuracy": BinaryAccuracy(**at),
        "balanced_accuracy": _BinaryBalancedAccuracy(**at),
        "precision": BinaryPrecision(**at),
        "recall": BinaryRecall(**at),
        "specificity": BinarySpecificity(**at),
        "negative_predictive_value": BinaryNegativePredictiveValue(**at),
        "mcc": BinaryMatthewsCorrCoef(**at),
        "cohen_kappa": BinaryCohenKappa(**at),
        "auroc": BinaryAUROC(),
        "average_precision": BinaryAveragePrecision(),
        **{count: _BinaryCount(count, **at) for count in _BinaryCount._COUNTS},  # noqa: SLF001
    }


def _probabilities_and_labels(outputs: torch.Tensor, targets: torch.Tensor) -> Batch:
    return torch.sigmoid(outputs).reshape(-1), targets.reshape(-1).int()


BINARY_CLASSIFICATION_METRICS = tuple(_binary_metrics(0.5))


def binary_classification_metrics(threshold: float = 0.5) -> MetricSet:
    """Return metrics for one logit per example and labels of 0 or 1.

    The logit is turned into a probability; `threshold` divides positive from
    negative for every metric but AUROC and average precision, which use the
    probability itself.
    """
    return MetricSet(
        name="binary_classification",
        version=1,
        params={"threshold": threshold, "metrics": list(BINARY_CLASSIFICATION_METRICS)},
        make=functools.partial(_binary_metrics, threshold),
        prepare=_probabilities_and_labels,
    )
