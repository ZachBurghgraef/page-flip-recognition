"""Experiments: declared as Pydantic models (ADR 0004), checked, then run.

A Project subclasses `ExperimentDeclaration`, narrowing `architecture` to
`architecture_choice(load_architectures(...))`. `check` passes one real batch
of a declared Experiment forward before anything is trained; `run` runs its
Study and registers its Candidate (ADR 0003).
"""

from ml_framework.experiments.bootstrap import ConfidenceInterval, group_bootstrap
from ml_framework.experiments.check import (
    CheckError,
    CheckResult,
    check,
    smoke_check,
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
from ml_framework.experiments.runner import (
    Bootstrap,
    NoCandidateError,
    Registration,
    RunOptions,
    StudyResult,
    median_best_epochs,
    run,
    source_tags,
)

__all__ = [
    "DECLARATION_NAME",
    "AugmentationStage",
    "AugmentationTransform",
    "Bootstrap",
    "CheckError",
    "CheckResult",
    "ChoiceBounds",
    "ConfidenceInterval",
    "CrossValidation",
    "DataPipelineDeclaration",
    "ExperimentDeclaration",
    "FloatRangeBounds",
    "GrayscaleStage",
    "ImageSourceStage",
    "NoCandidateError",
    "NormalizeStage",
    "Registration",
    "ResizeStage",
    "RunOptions",
    "StudyResult",
    "StudySettings",
    "TrainingSettings",
    "VariantMismatchError",
    "architecture_choice",
    "check",
    "group_bootstrap",
    "load_declaration",
    "median_best_epochs",
    "metric_choice",
    "run",
    "smoke_check",
    "source_tags",
]
