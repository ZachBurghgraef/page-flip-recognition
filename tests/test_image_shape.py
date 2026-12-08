"""Page-flip's one ImageShape sizes both its Data Pipelines and its Architecture."""

import numpy as np
import pytest
import torch
from ml_framework.pipelines import inference_pipeline, training_pipeline

from page_flip_recognition.architectures.baseline_cnn import BaselineCNN
from page_flip_recognition.data_loaders.training_helpers import (
    ARCHITECTURE_INPUT,
    AUGMENTATIONS,
    IMAGE_SHAPE,
)


@pytest.mark.parametrize(
    "pipeline",
    [
        training_pipeline(IMAGE_SHAPE, augmentations=AUGMENTATIONS),
        inference_pipeline(IMAGE_SHAPE),
    ],
    ids=["training", "inference"],
)
def test_baseline_cnn_accepts_what_page_flips_pipelines_output(
    pipeline: object,
) -> None:
    """One Frame through either pipeline gives one Flip logit, with no shape error."""
    frame = np.random.default_rng(0).integers(0, 256, (90, 160, 3), dtype=np.uint8)
    tensor = pipeline(image=frame)["image"]  # type: ignore[operator]
    model = BaselineCNN(**ARCHITECTURE_INPUT).eval()

    with torch.no_grad():
        logits = model(tensor.unsqueeze(0))

    assert tuple(logits.shape) == (1, 1)
