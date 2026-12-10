"""Train one model and report its best validation score."""

from typing import Any

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger

from ml_framework.architectures import Architecture
from ml_framework.training.components import TrainingComponents


def train_model(
    config: dict[str, Any],
    data_module: type[L.LightningDataModule],
    architecture: type[Architecture],
    components: TrainingComponents,
    run_name: str | None = None,
) -> tuple[float, str, str | None]:
    """Train with early stopping on val_loss, logging to MLflow.

    `config` holds `input_shape` (the Data Pipeline's per-example tensor shape)
    and `num_outputs`, along with the hyperparameters. `components` are the
    Project's loss, optimizer and metric set. Checkpoints go under
    `config["checkpoint_dir"]`, a folder the Project chooses. Return the best
    val_loss, the path of its checkpoint, and the MLflow run id.
    """
    logger = MLFlowLogger(
        experiment_name=config["experiment_name"],
        tracking_uri=config["tracking_uri"],
        run_name=run_name,
        log_model=True,
    )

    checkpoint = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        filename="epoch_{epoch}--val_loss_{val_loss:.4f}",
        auto_insert_metric_name=False,
    )

    trainer = L.Trainer(
        max_epochs=config["max_epochs"],
        logger=logger,
        callbacks=[
            checkpoint,
            EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=config["early_stopping_patience"],
            ),
        ],
        deterministic=False,
        log_every_n_steps=10,
        default_root_dir=config["checkpoint_dir"],
    )

    data_module = data_module(**config)

    # The config also holds trainer settings; the Architecture takes its own.
    model = architecture.from_config(config, components=components)

    trainer.fit(model, datamodule=data_module)

    best_score = checkpoint.best_model_score
    if best_score is None:
        msg = "Finished Training without a validation score"
        raise RuntimeError(msg)

    return float(best_score), checkpoint.best_model_path, logger.run_id
