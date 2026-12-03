import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger


def train_model(config: dict, data_module, model, run_name: str | None = None):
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
        default_root_dir="outputs/checkpoints"
    )

    data_module = data_module(**config)

    model = model(
        **config
    )

    trainer.fit(model, datamodule=data_module)

    best_score = checkpoint.best_model_score
    if best_score is None:
        raise RuntimeError("Finished Training without a validation score")

    return float(best_score), checkpoint.best_model_path, logger.run_id