"""Image Data Pipelines built with Albumentations.

The Project chooses the ImageShape and the training augmentations. Each pipeline
takes an RGB image (as `pipeline(image=array)`) and returns a float tensor of
shape (channels, height, width) under the "image" key: the input shape every
Architecture fed by it must accept.
"""

import dataclasses
import enum
from collections.abc import Sequence

import albumentations as A
from albumentations.pytorch import ToTensorV2


class Channels(enum.IntEnum):
    """How many colour channels a pipeline's output tensor has."""

    GRAYSCALE = 1
    RGB = 3


@dataclasses.dataclass(frozen=True)
class ImageShape:
    """The size and channels of every image a Data Pipeline outputs."""

    height: int
    width: int
    channels: Channels

    def __post_init__(self) -> None:
        """Read a plain channel count as Channels, refusing any other count."""
        object.__setattr__(self, "channels", Channels(self.channels))


def _resize_stages(shape: ImageShape) -> list[A.BasicTransform]:
    gray = (
        [A.ToGray(num_output_channels=1, p=1)]
        if shape.channels == Channels.GRAYSCALE
        else []
    )
    return [*gray, A.Resize(shape.height, shape.width)]


def _to_tensor_stages(shape: ImageShape) -> list[A.BasicTransform]:
    channels = int(shape.channels)
    return [A.Normalize(mean=(0.5,) * channels, std=(0.5,) * channels), ToTensorV2()]


def training_pipeline(
    shape: ImageShape, *, augmentations: Sequence[A.BasicTransform]
) -> A.Compose:
    """Return the pipeline that fits weights, running the Project's augmentations."""
    return A.Compose(
        [*_resize_stages(shape), *augmentations, *_to_tensor_stages(shape)]
    )


def inference_pipeline(shape: ImageShape) -> A.Compose:
    """Return the non-augmenting pipeline for validation, testing and prediction."""
    return A.Compose([*_resize_stages(shape), *_to_tensor_stages(shape)])
