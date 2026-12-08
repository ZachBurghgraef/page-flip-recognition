"""Page-flip's Data Pipeline computes the input shape its Architecture is built for."""

import pathlib

import pytest
import torch
from ml_framework.pipelines import Channels, ImageShape

from page_flip_recognition.architectures.baseline_cnn import BaselineCNN
from page_flip_recognition.data_loaders.training_helpers import (
    ARCHITECTURE_INPUT,
    BUILT_PIPELINE,
)

FRAME = pathlib.Path(__file__).parent / (
    "fixtures/source_dataset/training/flip/0001_000000001.jpg"
)


def test_page_flips_pipeline_outputs_one_grey_512_by_512_channel() -> None:
    """The ported stages (grayscale, 512x512 resize, normalize) give (1, 512, 512)."""
    assert BUILT_PIPELINE.output_shape == ImageShape(
        height=512, width=512, channels=Channels.GRAYSCALE
    )


@pytest.mark.parametrize(
    "pipeline",
    [BUILT_PIPELINE.training, BUILT_PIPELINE.evaluation],
    ids=["training", "evaluation"],
)
def test_baseline_cnn_accepts_what_page_flips_pipelines_output(
    pipeline: object,
) -> None:
    """One Frame through either pipeline gives one Flip logit, with no shape error."""
    tensor = pipeline(FRAME)  # type: ignore[operator]
    model = BaselineCNN(**ARCHITECTURE_INPUT).eval()

    with torch.no_grad():
        logits = model(tensor.unsqueeze(0))

    assert tuple(logits.shape) == (1, 1)
