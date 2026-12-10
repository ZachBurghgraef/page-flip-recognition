"""BaselineCNN: built from a Data Pipeline's output shape, trained under the contract.

The contract (BCE-with-logits, AdamW, the same metrics for training and
validation) lives on Architecture, so these tests cover it through BaselineCNN.
"""

import pathlib

import lightning as L
import optuna
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from ml_framework.architectures import Architecture
from ml_framework.architectures.base import DEFAULT_WEIGHT_DECAY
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

SMALL = ImageShape(height=16, width=24, channels=Channels.GRAYSCALE)
# What the trained fixture is built with, to find again after a checkpoint.
HIDDEN_SIZE = 32
LEARNING_RATE = 1e-2


def _batch(shape: ImageShape, size: int = 4) -> torch.Tensor:
    return torch.randn(size, int(shape.channels), shape.height, shape.width)


def test_it_declares_its_name_unit_and_search_space() -> None:
    """One image per example, under a stable name, with the default bounds."""
    assert BaselineCNN.name == "baseline_cnn"
    assert BaselineCNN.unit == Unit.ITEM
    assert set(BaselineCNN.search_space) == {
        "learning_rate",
        "weight_decay",
        "hidden_size",
        "batch_size",
        "dropout_rate",
    }


def test_built_from_a_pipelines_output_shape_it_gives_one_logit_per_image() -> None:
    """A Data Pipeline's output_shape is all it needs; output is (batch, 1)."""
    pipeline = DataPipeline(
        [
            image_source(),
            grayscale(),
            resize(height=40, width=32),
            normalize(mean=0.5, std=0.5),
        ]
    ).build()
    model = BaselineCNN(input_shape=pipeline.output_shape).eval()

    with torch.no_grad():
        logits = model(_batch(pipeline.output_shape, size=3))

    assert tuple(logits.shape) == (3, 1)


@pytest.mark.parametrize(
    "shape",
    [
        ImageShape(height=8, width=8, channels=Channels.GRAYSCALE),
        ImageShape(height=64, width=48, channels=Channels.RGB),
        ImageShape(height=130, width=200, channels=Channels.GRAYSCALE),
    ],
    ids=["8x8-grey", "64x48-rgb", "130x200-grey"],
)
def test_it_works_for_several_input_shapes_without_code_changes(
    shape: ImageShape,
) -> None:
    """Channels, height and width all come from the input shape."""
    model = BaselineCNN(input_shape=shape).eval()

    with torch.no_grad():
        assert tuple(model(_batch(shape)).shape) == (4, 1)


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
    model = BaselineCNN.from_config({"input_shape": SMALL, **sampled})

    assert sampled == point
    assert model.hparams.hidden_size == point["hidden_size"]


def test_an_unknown_hyperparameter_is_refused() -> None:
    """A misspelt hyperparameter raises instead of being silently dropped."""
    with pytest.raises(TypeError, match="hiden_size"):
        BaselineCNN(input_shape=SMALL, hiden_size=64)


def test_from_config_ignores_settings_that_are_not_the_architectures() -> None:
    """A run config's data and trainer settings do not reach the constructor."""
    config = {
        "input_shape": SMALL,
        "batch_size": 16,
        "max_epochs": 3,
        "dropout_rate": 0.4,
    }
    model = BaselineCNN.from_config(config)

    assert "batch_size" not in model.hparams
    assert model.hparams.dropout_rate == config["dropout_rate"]


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[L.Trainer, Architecture]:
    """Fit BaselineCNN for one epoch on random images, as a Trial would."""
    L.seed_everything(0)
    images = torch.randn(8, 1, SMALL.height, SMALL.width)
    labels = torch.tensor([0, 1] * 4)
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)
    model = BaselineCNN(
        input_shape=SMALL, hidden_size=HIDDEN_SIZE, learning_rate=LEARNING_RATE
    )
    trainer = L.Trainer(
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path_factory.mktemp("trainer"),
    )
    trainer.fit(model, train_dataloaders=loader, val_dataloaders=loader)
    return trainer, model


def test_training_and_validation_log_the_same_metrics(
    trained: tuple[L.Trainer, Architecture],
) -> None:
    """F1, accuracy, precision, recall and loss, as train_<name> and val_<name>."""
    trainer, _ = trained
    metrics = ("f1", "accuracy", "precision", "recall", "loss")

    assert set(trainer.logged_metrics) == {
        f"{stage}_{metric}" for stage in ("train", "val") for metric in metrics
    }


def test_the_optimizer_is_adamw_with_the_saved_hyperparameters(
    trained: tuple[L.Trainer, Architecture],
) -> None:
    """AdamW gets the learning rate and weight decay the model was built with."""
    trainer, _ = trained
    [optimizer] = trainer.optimizers

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.defaults["lr"] == LEARNING_RATE
    assert optimizer.defaults["weight_decay"] == DEFAULT_WEIGHT_DECAY


def test_a_checkpoint_round_trips_with_its_input_shape(
    trained: tuple[L.Trainer, Architecture], tmp_path: pathlib.Path
) -> None:
    """load_from_checkpoint rebuilds the same network, input shape included."""
    trainer, model = trained
    path = tmp_path / "model.ckpt"
    trainer.save_checkpoint(path)

    loaded = BaselineCNN.load_from_checkpoint(path).eval()
    batch = _batch(SMALL)
    with torch.no_grad():
        expected = model.eval()(batch)
        actual = loaded(batch)

    assert loaded.hparams.input_shape == {"height": 16, "width": 24, "channels": 1}
    assert type(loaded.hparams.input_shape["channels"]) is int
    assert loaded.hparams.hidden_size == HIDDEN_SIZE
    torch.testing.assert_close(actual, expected)
