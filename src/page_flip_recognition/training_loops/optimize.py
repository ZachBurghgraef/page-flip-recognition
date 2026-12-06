"""Run a Study and report its best Trial."""

import logging
from typing import Any

import lightning as L
import optuna

from page_flip_recognition.training_loops.objective import build_objective

logger = logging.getLogger(__name__)


def run_optimization(
    config: dict[str, Any],
    data_module: type[L.LightningDataModule],
    model: type[L.LightningModule],
) -> None:
    """Run `config["n_trials"]` Trials, minimising val_loss, and log the best one."""
    study = optuna.create_study(
        study_name=config["study_name"],
        storage="sqlite:///outputs/optuna.db",
        direction="minimize",
        load_if_exists=True,
    )

    study.optimize(
        build_objective(config, data_module=data_module, model=model),
        n_trials=config["n_trials"],
    )

    logger.info("Best trial: %s", study.best_trial.number)
    logger.info("Best value: %s", study.best_value)
    logger.info("MLflow run: %s", study.best_trial.user_attrs["mlflow_run_id"])
