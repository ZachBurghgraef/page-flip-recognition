"""The Optuna objective: one Trial of an Experiment."""

from collections.abc import Callable
from typing import Any

import lightning as L
import optuna

from ml_framework.architectures import Architecture
from ml_framework.training.components import TrainingComponents
from ml_framework.training.train import train_model


def build_objective(
    base_config: dict[str, Any],
    data_module: type[L.LightningDataModule],
    architecture: type[Architecture],
    components: TrainingComponents,
) -> Callable[[optuna.Trial], float]:
    """Return an objective that trains one Trial and returns its best val_loss.

    Each Trial draws its hyperparameters from the Architecture's Search Space.
    """

    def objective(trial: optuna.Trial) -> float:
        config = {**base_config, **architecture.search_space.suggest(trial)}

        score, checkpoint_path, mlflow_run_id = train_model(
            config=config,
            data_module=data_module,
            architecture=architecture,
            components=components,
            run_name=f"trial-{trial.number}",
        )

        trial.set_user_attr("checkpoint_path", checkpoint_path)
        trial.set_user_attr("mlflow_run_id", mlflow_run_id)

        return score

    return objective
