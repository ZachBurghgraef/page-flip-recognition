"""Build image Data Pipelines whose output size and channels are parameters."""

import numpy as np
import pytest

from ml_framework.pipelines import inference_pipeline, training_pipeline


@pytest.mark.parametrize("build", [training_pipeline, inference_pipeline])
@pytest.mark.parametrize("channels", [1, 3])
def test_a_pipeline_turns_an_rgb_image_into_a_tensor_of_the_requested_shape(
    build: object, channels: int
) -> None:
    """Any RGB image comes out as a float tensor of (channels, height, width)."""
    pipeline = build(height=24, width=40, channels=channels)  # type: ignore[operator]
    image = np.random.default_rng(0).integers(0, 256, (61, 83, 3), dtype=np.uint8)

    tensor = pipeline(image=image)["image"]

    assert tuple(tensor.shape) == (channels, 24, 40)
    assert tensor.dtype.is_floating_point
