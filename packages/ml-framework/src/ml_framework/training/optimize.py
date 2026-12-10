"""Run a Study and report its best Trial."""

import logging
from typing import Any

import lightning as L
import optuna

from ml_framework.architectures import Architecture
from ml_framework.training.components import TrainingComponents
from ml_framework.training.objective import build_objective

logger = logging.getLogger(__name__)


def run_optimization(
    config: dict[str, Any],
    data_module: type[L.LightningDataModule],
    architecture: type[Architecture],
    components: TrainingComponents,
) -> None:
    """Run `config["n_trials"]` Trials, minimising val_loss, and log the best one.

    The Study is stored at `config["optuna_storage"]`, an Optuna storage URL the
    Project chooses.
    """
    study = optuna.create_study(
        study_name=config["study_name"],
        storage=config["optuna_storage"],
        direction="minimize",
        load_if_exists=True,
    )

    study.optimize(
        build_objective(
            config,
            data_module=data_module,
            architecture=architecture,
            components=components,
        ),
        n_trials=config["n_trials"],
    )

    logger.info("Best trial: %s", study.best_trial.number)
    logger.info("Best value: %s", study.best_value)
    logger.info("MLflow run: %s", study.best_trial.user_attrs["mlflow_run_id"])
