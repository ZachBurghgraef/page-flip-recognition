"""Broken on purpose (#12): names an Architecture nobody registered."""

from ml_framework.experiments import (
    DataPipelineDeclaration,
    ImageSourceStage,
    ResizeStage,
    TrainingSettings,
)

from page_flip_recognition.experiment import Experiment, Study

EXPERIMENT = Experiment(
    name="broken-unregistered-architecture",
    dataset_run_id="a13e111b18d646deb558671dade45967",
    data_pipeline=DataPipelineDeclaration(
        stages=(ImageSourceStage(), ResizeStage(height=64, width=64))
    ),
    architecture="resnet50",
    study=Study(n_trials=1, objective="f1", direction="maximize"),
    cross_validation=None,
    training=TrainingSettings(max_epochs=1, early_stopping_patience=1),
)
