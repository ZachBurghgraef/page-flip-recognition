"""Experiments: declared as Pydantic models (ADR 0004), checked before a Study runs.

A Project subclasses `ExperimentDeclaration`, narrowing `architecture` to
`architecture_choice(load_architectures(...))`. `check` passes one real batch
of a declared Experiment forward before anything is trained.
"""

from ml_framework.experiments.check import (
    CheckError,
    CheckResult,
    check,
    pass_forward,
)
from ml_framework.experiments.declaration import (
    DECLARATION_NAME,
    ChoiceBounds,
    CrossValidation,
    ExperimentDeclaration,
    FloatRangeBounds,
    StudySettings,
    TrainingSettings,
    VariantMismatchError,
    architecture_choice,
    load_declaration,
    metric_choice,
)
from ml_framework.experiments.pipeline import (
    AugmentationStage,
    AugmentationTransform,
    DataPipelineDeclaration,
    GrayscaleStage,
    ImageSourceStage,
    NormalizeStage,
    ResizeStage,
)

__all__ = [
    "DECLARATION_NAME",
    "AugmentationStage",
    "AugmentationTransform",
    "CheckError",
    "CheckResult",
    "ChoiceBounds",
    "CrossValidation",
    "DataPipelineDeclaration",
    "ExperimentDeclaration",
    "FloatRangeBounds",
    "GrayscaleStage",
    "ImageSourceStage",
    "NormalizeStage",
    "ResizeStage",
    "StudySettings",
    "TrainingSettings",
    "VariantMismatchError",
    "architecture_choice",
    "check",
    "load_declaration",
    "metric_choice",
    "pass_forward",
]
