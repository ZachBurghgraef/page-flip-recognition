"""BaselineCNN on Frames, with the Split grouped by Recording (ADR 0002).

The Dataset Variant is `frame-grouped`: Frame unit, 70/10/20 grouped by
Recording, finalized in page-flip's Project store. The Study validates on its
Validation set: cross-validation isn't offered for a neural network (ML
Framework ADR 0007). The Data Pipeline is the one page-flip has trained
with: grayscale 512x512 Frames, augmented in training only.
"""

from ml_framework.experiments import (
    AugmentationStage,
    DataPipelineDeclaration,
    GrayscaleStage,
    ImageSourceStage,
    NormalizeStage,
    ResizeStage,
    TrainingSettings,
)

from page_flip_recognition.experiment import Experiment, Study

EXPERIMENT = Experiment(
    name="frame-grouped-baseline-cnn",
    dataset_run_id="a13e111b18d646deb558671dade45967",  # frame-grouped
    data_pipeline=DataPipelineDeclaration(
        stages=(
            ImageSourceStage(),
            GrayscaleStage(),
            ResizeStage(height=512, width=512),
            AugmentationStage(transform="Rotate", params={"limit": 90, "p": 0.5}),
            AugmentationStage(transform="HorizontalFlip", params={"p": 0.5}),
            AugmentationStage(transform="Blur", params={"blur_limit": 3, "p": 0.2}),
            NormalizeStage(mean=0.5, std=0.5),
        )
    ),
    architecture="baseline_cnn",
    study=Study(
        n_trials=25,
        objective="f1",
        direction="maximize",
        additional_metrics=("accuracy", "precision", "recall"),
    ),
    cross_validation=None,
    training=TrainingSettings(max_epochs=100, early_stopping_patience=10),
)
