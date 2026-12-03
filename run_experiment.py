from src.training_loops.optimize import run_optimization

run_config = {
    "experiment_name": "TestNet_Early_Stop",
    "study_name": "TestNetv1_Study",

    "tracking_uri": r"sqlite:///outputs/mlflow.db",

    "in_channels": 1,

    "max_epochs": 100,
    "early_stopping_patience": 10,
    "num_workers": 8,
    "n_trials": 25,

}

from src.architectures.test_net import TestingNet
model = TestingNet


from src.data_loaders.training_helpers import PageFlipDataModule
data_module = PageFlipDataModule

run_optimization(config=run_config, data_module=data_module, model=model)