"""Image Data Pipelines built with Albumentations; the Project picks size and channels.

Each pipeline takes an RGB image (as `pipeline(image=array)`) and returns a
float tensor of shape (channels, height, width) under the "image" key.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

GRAYSCALE = 1
RGB = 3


def _base(height: int, width: int, channels: int) -> list[A.BasicTransform]:
    if channels not in (GRAYSCALE, RGB):
        msg = f"channels must be {GRAYSCALE} or {RGB}, not {channels}"
        raise ValueError(msg)
    gray = [A.ToGray(num_output_channels=1, p=1)] if channels == GRAYSCALE else []
    return [*gray, A.Resize(height, width)]


def _to_tensor(channels: int) -> list[A.BasicTransform]:
    return [A.Normalize(mean=(0.5,) * channels, std=(0.5,) * channels), ToTensorV2()]


def training_pipeline(*, height: int, width: int, channels: int) -> A.Compose:
    """Return the augmenting pipeline used to fit weights."""
    return A.Compose(
        [
            *_base(height, width, channels),
            A.Rotate(limit=90, p=0.5),
            A.HorizontalFlip(p=0.5),
            A.Blur(blur_limit=3, p=0.2),
            *_to_tensor(channels),
        ]
    )


def inference_pipeline(*, height: int, width: int, channels: int) -> A.Compose:
    """Return the non-augmenting pipeline for validation, testing and prediction."""
    return A.Compose([*_base(height, width, channels), *_to_tensor(channels)])
