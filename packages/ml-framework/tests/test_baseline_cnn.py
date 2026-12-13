"""BaselineCNN: built from a Data Pipeline's per-example shape, for any image size."""

import optuna
import pytest
import torch

from ml_framework.architectures import baseline_cnn
from ml_framework.architectures.baseline_cnn import BaselineCNN
from ml_framework.pipelines import (
    Channels,
    DataPipeline,
    ImageShape,
    grayscale,
    image_source,
    normalize,
    resize,
)
from ml_framework.profile import Unit

SMALL = (1, 16, 24)


def test_it_declares_its_name_unit_rank_and_search_space() -> None:
    """One image per example, of rank 3, under a stable name, with default bounds."""
    assert BaselineCNN.name == "baseline_cnn"
    assert BaselineCNN.unit == Unit.ITEM
    assert BaselineCNN.input_rank == len(SMALL)
    assert set(BaselineCNN.search_space) == {
        "learning_rate",
        "weight_decay",
        "hidden_size",
        "batch_size",
        "dropout_rate",
    }


def test_built_from_a_pipelines_output_shape_it_gives_one_output_per_image() -> None:
    """The Data Pipeline's tensor_shape is all it needs; output is (batch, 1)."""
    pipeline = DataPipeline(
        [
            image_source(),
            grayscale(),
            resize(height=40, width=32),
            normalize(mean=0.5, std=0.5),
        ]
    ).build()
    shape = pipeline.output_shape.tensor_shape
    model = BaselineCNN(input_shape=shape, num_outputs=1).eval()

    with torch.no_grad():
        outputs = model(torch.randn(3, *shape))

    assert tuple(outputs.shape) == (3, 1)


@pytest.mark.parametrize(
    "image",
    [
        ImageShape(height=8, width=8, channels=Channels.GRAYSCALE),
        ImageShape(height=64, width=48, channels=Channels.RGB),
        ImageShape(height=130, width=200, channels=Channels.GRAYSCALE),
    ],
    ids=["8x8-grey", "64x48-rgb", "130x200-grey"],
)
@pytest.mark.parametrize("num_outputs", [1, 3])
def test_it_works_for_several_input_shapes_and_output_counts(
    image: ImageShape, num_outputs: int
) -> None:
    """Channels come from the input shape; the pool absorbs height and width."""
    model = BaselineCNN(input_shape=image.tensor_shape, num_outputs=num_outputs)

    with torch.no_grad():
        outputs = model.eval()(torch.randn(4, *image.tensor_shape))

    assert tuple(outputs.shape) == (4, num_outputs)


@pytest.mark.parametrize("shape", [(16, 24), (1, 1, 16, 24)], ids=["rank-2", "rank-4"])
def test_an_input_that_is_not_rank_3_is_refused(shape: tuple[int, ...]) -> None:
    """Anything but (channels, height, width) raises, naming the rank it takes."""
    with pytest.raises(ValueError, match="rank 3"):
        BaselineCNN(input_shape=shape, num_outputs=1)


def test_its_search_space_can_be_sampled_with_a_fixed_trial() -> None:
    """A FixedTrial's point comes back whole, and builds a model."""
    point = {
        "learning_rate": 1e-3,
        "weight_decay": 1e-5,
        "hidden_size": 64,
        "batch_size": 16,
        "dropout_rate": 0.3,
    }

    sampled = BaselineCNN.search_space.suggest(optuna.trial.FixedTrial(point))
    model = BaselineCNN.from_config({"input_shape": SMALL, "num_outputs": 1, **sampled})

    assert sampled == point
    assert model.hparams.hidden_size == point["hidden_size"]


@pytest.mark.parametrize("size", [(16, 16), (8, 8), (2, 2), (13, 21), (5, 3)])
def test_its_pool_averages_the_same_windows_as_torchs_adaptive_pool(
    size: tuple[int, int],
) -> None:
    """Bit for bit when the size divides evenly into 8x8, to float error otherwise."""
    features = torch.randn(2, 4, *size)

    ours = baseline_cnn.AdaptiveAvgPool2d((8, 8))(features)
    torchs = torch.nn.AdaptiveAvgPool2d((8, 8))(features)

    if size[0] % 8 == 0 and size[1] % 8 == 0:
        assert torch.equal(ours, torchs)
    else:
        torch.testing.assert_close(ours, torchs)
