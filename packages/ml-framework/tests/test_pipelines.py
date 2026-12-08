"""Build image Data Pipelines from the Project's ImageShape and augmentations."""

import albumentations as A
import numpy as np
import pytest

from ml_framework.pipelines import (
    Channels,
    ImageShape,
    inference_pipeline,
    training_pipeline,
)


def _rgb_image() -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, (61, 83, 3), dtype=np.uint8)


@pytest.mark.parametrize(
    "build",
    [lambda shape: training_pipeline(shape, augmentations=[]), inference_pipeline],
)
@pytest.mark.parametrize("channels", [Channels.GRAYSCALE, Channels.RGB])
def test_a_pipeline_turns_an_rgb_image_into_a_tensor_of_the_requested_shape(
    build: object, channels: Channels
) -> None:
    """Any RGB image comes out as a float tensor of (channels, height, width)."""
    shape = ImageShape(height=24, width=40, channels=channels)
    pipeline = build(shape)  # type: ignore[operator]

    tensor = pipeline(image=_rgb_image())["image"]

    assert tuple(tensor.shape) == (int(channels), 24, 40)
    assert tensor.dtype.is_floating_point


def test_an_image_shape_only_has_grayscale_or_rgb_channels() -> None:
    """Two channels is neither, so the shape is refused when it is made."""
    with pytest.raises(ValueError, match="2"):
        ImageShape(height=24, width=40, channels=2)  # type: ignore[arg-type]


def test_a_shape_with_a_plain_channel_count_is_the_same_shape() -> None:
    """`channels=1` is read as GRAYSCALE, so either spelling names one shape."""
    assert ImageShape(height=8, width=8, channels=1) == ImageShape(  # type: ignore[arg-type]
        height=8, width=8, channels=Channels.GRAYSCALE
    )


def test_training_runs_the_projects_augmentations_and_inference_never_does() -> None:
    """A certain horizontal mirror shows up in training output, not in inference."""
    shape = ImageShape(height=24, width=40, channels=Channels.RGB)
    image = _rgb_image()

    plain = inference_pipeline(shape)(image=image)["image"]
    unaugmented = training_pipeline(shape, augmentations=[])(image=image)["image"]
    mirrored = training_pipeline(shape, augmentations=[A.HorizontalFlip(p=1)])(
        image=image
    )["image"]

    assert np.array_equal(unaugmented.numpy(), plain.numpy())
    assert np.array_equal(mirrored.numpy(), plain.numpy()[:, :, ::-1])
