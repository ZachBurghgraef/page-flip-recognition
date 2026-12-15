"""Training Components are described as JSON and hashed, and compute what they say."""

import json

import pytest
import torch

from ml_framework.training.components import (
    BINARY_CLASSIFICATION_METRICS,
    Loss,
    TrainingComponents,
    adamw,
    bce_with_logits,
    binary_classification_metrics,
)


def _components(**overrides: object) -> TrainingComponents:
    chosen = {
        "loss": bce_with_logits(),
        "optimizer": adamw(),
        "metrics": binary_classification_metrics(),
        **overrides,
    }
    return TrainingComponents(**chosen)  # type: ignore[arg-type]


def test_the_description_names_each_component_by_role_as_json() -> None:
    """Name, version and params of the loss, optimizer and metric set."""
    description = _components().description()

    assert json.loads(json.dumps(description)) == description
    assert description["optimizer"] == {
        "name": "adamw",
        "version": 1,
        "params": {"learning_rate": 1e-3, "weight_decay": 1e-4},
    }
    assert description["loss"]["name"] == "bce_with_logits"
    assert description["metrics"]["params"]["metrics"] == list(
        BINARY_CLASSIFICATION_METRICS
    )


def test_equal_declarations_hash_alike_and_any_change_differs() -> None:
    """A different optimizer setting or metric threshold gives a different hash."""
    assert _components().hash() == _components().hash()
    assert _components().hash() != _components(optimizer=adamw(weight_decay=0)).hash()
    assert (
        _components().hash()
        != _components(metrics=binary_classification_metrics(threshold=0.7)).hash()
    )
    assert adamw().hash() != adamw(learning_rate=1).hash()


def test_params_that_are_not_json_are_refused() -> None:
    """The description and hash need JSON params."""
    with pytest.raises(TypeError, match="not JSON"):
        Loss(name="odd", version=1, params={"x": object()}, compute=torch.add)


def test_the_binary_metrics_score_a_known_batch() -> None:
    """Confusion counts and the metrics built on them, for one known batch."""
    metric_set = binary_classification_metrics()
    metrics = metric_set.collection("val")
    # Probabilities 0.9, 0.8, 0.2, 0.7 against labels 1, 0, 0, 1:
    # tp=2 (0.9, 0.7), fp=1 (0.8), tn=1 (0.2), fn=0.
    logits = torch.logit(torch.tensor([[0.9], [0.8], [0.2], [0.7]]))
    labels = torch.tensor([1, 0, 0, 1])

    metrics.update(*metric_set.prepare(logits, labels))
    scores = {name: float(value) for name, value in metrics.compute().items()}

    assert set(scores) == {f"val_{name}" for name in BINARY_CLASSIFICATION_METRICS}
    expected = {
        "val_tp": 2,
        "val_fp": 1,
        "val_tn": 1,
        "val_fn": 0,
        "val_recall": 1.0,
        "val_specificity": 0.5,
        "val_balanced_accuracy": 0.75,
        "val_precision": 2 / 3,
        "val_accuracy": 0.75,
        "val_auroc": 0.75,
    }
    assert {name: scores[name] for name in expected} == pytest.approx(expected)


def test_bce_with_logits_takes_labels_of_any_matching_shape() -> None:
    """Labels of shape (batch,) are matched to outputs of (batch, 1)."""
    outputs = torch.zeros(4, 1)

    loss = bce_with_logits().compute(outputs, torch.tensor([0, 1, 0, 1]))

    assert float(loss) == pytest.approx(float(torch.log(torch.tensor(2.0))))
