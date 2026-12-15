"""Data Pipeline declarations: the Pipeline Stages an Experiment chooses, as data.

Each Pipeline Stage of `ml_framework.pipelines` has a declaration, told apart
by its `stage` literal, so a declaration names its stages and their params
in JSON and an editor can autocomplete them. `DataPipelineDeclaration.build()`
returns the `DataPipeline` those stages make. Declaring needs no data: the
stage order and every Augmentation's params are checked when it is parsed.
"""

import enum
import inspect
from typing import Annotated, Literal

import albumentations as A
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from ml_framework.pipelines import (
    DataPipeline,
    PipelineStage,
    StageKind,
    albumentations_stage,
    grayscale,
    image_source,
    normalize,
    resize,
)

# The version of the Augmentation stages declared here; bump it if how a
# declared Augmentation is built changes.
AUGMENTATION_VERSION = 1

# Albumentations' abstract bases and wrappers, which are not transforms to run,
# and Lambda, whose params are functions and so can't be declared as JSON.
_NOT_TRANSFORMS = frozenset(
    {
        "BasicTransform",
        "DualTransform",
        "ImageOnlyTransform",
        "Lambda",
        "NoOp",
        "Transform3D",
        "ToTensor3D",
        "ToTensorV2",
    }
)

AugmentationTransform = enum.StrEnum(
    "AugmentationTransform",
    {
        name: name
        for name, cls in sorted(vars(A).items())
        if inspect.isclass(cls)
        and issubclass(cls, A.BasicTransform)
        and not inspect.isabstract(cls)
        and name not in _NOT_TRANSFORMS
    },
    module=__name__,
)
AugmentationTransform.__doc__ = "An Albumentations transform an Augmentation can run."


class Declared(BaseModel):
    """A declared choice: frozen, and refusing any field it does not name."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ImageSourceStage(Declared):
    """The Source that reads an image Item as an RGB array."""

    stage: Literal["image_source"] = "image_source"

    def build(self) -> PipelineStage:
        """Return the Pipeline Stage."""
        return image_source()


class GrayscaleStage(Declared):
    """The Preprocessing stage that keeps one grey channel."""

    stage: Literal["grayscale"] = "grayscale"

    def build(self) -> PipelineStage:
        """Return the Pipeline Stage."""
        return grayscale()


class ResizeStage(Declared):
    """The Preprocessing stage that resizes to `height` by `width`."""

    stage: Literal["resize"] = "resize"
    height: int = Field(gt=0)
    width: int = Field(gt=0)

    def build(self) -> PipelineStage:
        """Return the Pipeline Stage."""
        return resize(height=self.height, width=self.width)


class NormalizeStage(Declared):
    """The Preprocessing stage that scales pixels to (x / 255 - mean) / std."""

    stage: Literal["normalize"] = "normalize"
    mean: float
    std: float = Field(gt=0)

    def build(self) -> PipelineStage:
        """Return the Pipeline Stage."""
        return normalize(mean=self.mean, std=self.std)


class AugmentationStage(Declared):
    """An Augmentation running one Albumentations `transform` built from `params`.

    The transform is built when the declaration is parsed, so a param it
    doesn't take is rejected then. Whether it keeps the shape is checked when
    the Data Pipeline is built.
    """

    stage: Literal["augmentation"] = "augmentation"
    transform: AugmentationTransform
    params: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _builds(self) -> "AugmentationStage":
        accepted = inspect.signature(getattr(A, self.transform)).parameters
        unknown = sorted(set(self.params) - set(accepted))
        if unknown:
            msg = (
                f"Augmentation {self.transform} takes no params {unknown}; "
                f"it takes {sorted(accepted)}"
            )
            raise ValueError(msg)
        try:
            self.build()
        except (TypeError, ValueError) as error:
            msg = (
                f"Augmentation {self.transform} can't be built from "
                f"{self.params}: {error}"
            )
            raise ValueError(msg) from error
        return self

    def build(self) -> PipelineStage:
        """Return the Pipeline Stage."""
        return albumentations_stage(
            getattr(A, self.transform),
            kind=StageKind.AUGMENTATION,
            version=AUGMENTATION_VERSION,
            **self.params,
        )


StageDeclaration = Annotated[
    ImageSourceStage
    | GrayscaleStage
    | ResizeStage
    | NormalizeStage
    | AugmentationStage,
    Field(discriminator="stage"),
]


class DataPipelineDeclaration(Declared):
    """A Data Pipeline's Pipeline Stages, in order, starting with its Source."""

    stages: tuple[StageDeclaration, ...]

    @model_validator(mode="after")
    def _in_order(self) -> "DataPipelineDeclaration":
        self.build()  # DataPipeline raises ValueError naming a misplaced SOURCE
        return self

    def build(self) -> DataPipeline:
        """Return the Data Pipeline of the declared stages."""
        return DataPipeline([stage.build() for stage in self.stages])
