"""Run the TestNet Study: tune TestingNet on the provider's Split."""

import logging

from page_flip_recognition.architectures.test_net import TestingNet
from page_flip_recognition.data_loaders.training_helpers import PageFlipDataModule
from page_flip_recognition.training_loops.optimize import run_optimization

logging.basicConfig(level=logging.INFO)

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

model = TestingNet

data_module = PageFlipDataModule

run_optimization(config=run_config, data_module=data_module, model=model)
