import optuna

from page_flip_recognition.training_loops.train import train_model


def build_objective(base_config: dict, data_module, model):
    def objective(trial: optuna.Trial) -> float:
        config = {
            **base_config,
            "learning_rate": trial.suggest_float(
                "learning_rate",
                1e-5,
                1e-2,
                log=True,
            ),
            "weight_decay": trial.suggest_float(
                "weight_decay",
                1e-8,
                1e-2,
                log=True,
            ),
            "hidden_size": trial.suggest_categorical(
                "hidden_size",
                [32, 64, 128, 256],
            ),
            "batch_size": trial.suggest_categorical(
                "batch_size",
                [16, 32, 64],
            ),
            "dropout_rate": trial.suggest_float(
                "dropout_rate",
                0.2,
                0.6,
            ),
        }

        score, checkpoint_path, mlflow_run_id = train_model(
            config=config,
            data_module=data_module,
            model=model,
            run_name=f"trial-{trial.number}",
        )

        trial.set_user_attr("checkpoint_path", checkpoint_path)
        trial.set_user_attr("mlflow_run_id", mlflow_run_id)

        return score

    return objective
