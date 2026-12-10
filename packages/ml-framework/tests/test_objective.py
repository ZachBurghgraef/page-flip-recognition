"""Each Trial draws its hyperparameters from the Architecture's Search Space."""

from typing import Any

import optuna
import pytest

from ml_framework.architectures.baseline_cnn import BaselineCNN
from ml_framework.training import objective

SCORE = 0.5


def test_a_trial_trains_with_a_point_from_the_architectures_search_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The base config passes through, and every Search Space name is filled in."""
    seen: list[dict[str, Any]] = []

    def fake_train(config: dict[str, Any], **_: object) -> tuple[float, str, str]:
        seen.append(config)
        return SCORE, "best.ckpt", "run-id"

    monkeypatch.setattr(objective, "train_model", fake_train)
    point = {
        "learning_rate": 1e-4,
        "weight_decay": 1e-6,
        "hidden_size": 32,
        "batch_size": 64,
        "dropout_rate": 0.5,
    }
    run = objective.build_objective({"max_epochs": 1}, object, BaselineCNN)  # type: ignore[arg-type]

    score = run(optuna.trial.FixedTrial(point))

    assert score == SCORE
    assert seen == [{"max_epochs": 1, **point}]
