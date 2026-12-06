import optuna

from page_flip_recognition.training_loops.objective import build_objective


def run_optimization(config: dict, data_module, model):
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

    print(f"Best trial: {study.best_trial.number}")
    print(f"Best value: {study.best_value}")
    print("MLflow run:", study.best_trial.user_attrs["mlflow_run_id"])
