"""The Architecture contract: shape in, outputs out, trained with injected components.

The ML Framework fixes only shape. Loss, optimizer and metrics come from the
TrainingComponents a Project passes, so these tests inject their own.
"""

import pathlib

import lightning as L
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml_framework.architectures import Architecture, Choice, SearchSpace
from ml_framework.architectures.baseline_cnn import BaselineCNN
from ml_framework.profile import Unit
from ml_framework.training.components import (
    BINARY_CLASSIFICATION_METRICS,
    Loss,
    TrainingComponents,
    adamw,
    bce_with_logits,
    binary_classification_metrics,
)

SHAPE = (1, 16, 24)
HIDDEN_SIZE = 32
LEARNING_RATE = 1e-2
COMPONENTS = TrainingComponents(
    loss=bce_with_logits(), optimizer=adamw(), metrics=binary_classification_metrics()
)


class WrongWidth(Architecture):
    """Says it gives num_outputs but always gives two."""

    name = "wrong_width"
    unit = Unit.ITEM
    input_rank = 1
    search_space = SearchSpace(width=Choice([2]))

    def build_network(
        self, input_shape: tuple[int, ...], num_outputs: int, width: int = 2
    ) -> nn.Module:
        """Return one layer of `width` outputs, ignoring num_outputs."""
        del num_outputs
        return nn.Linear(input_shape[0], width)


def _loader() -> DataLoader:
    images = torch.randn(8, *SHAPE)
    labels = torch.tensor([0, 1] * 4)
    return DataLoader(TensorDataset(images, labels), batch_size=4)


def _trainer(root: pathlib.Path) -> L.Trainer:
    return L.Trainer(
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=root,
    )


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[L.Trainer, Architecture]:
    """Fit BaselineCNN for one epoch on random images, as a Trial would."""
    L.seed_everything(0)
    model = BaselineCNN(
        input_shape=SHAPE,
        num_outputs=1,
        components=COMPONENTS,
        hidden_size=HIDDEN_SIZE,
        learning_rate=LEARNING_RATE,
    )
    trainer = _trainer(tmp_path_factory.mktemp("trainer"))
    trainer.fit(model, train_dataloaders=_loader(), val_dataloaders=_loader())
    return trainer, model


def test_every_metric_and_the_loss_are_logged_for_training_and_validation(
    trained: tuple[L.Trainer, Architecture],
) -> None:
    """Each metric of the injected set, plus the loss, as train_<m> and val_<m>."""
    trainer, _ = trained
    names = {*BINARY_CLASSIFICATION_METRICS, "loss"}

    assert set(trainer.logged_metrics) == {
        f"{set_name}_{name}" for set_name in ("train", "val") for name in names
    }


def test_the_test_set_is_logged_under_the_same_names(
    trained: tuple[L.Trainer, Architecture],
) -> None:
    """Evaluating on the Test set logs test_<m> for the same metrics."""
    trainer, model = trained

    [results] = trainer.test(model, dataloaders=_loader(), verbose=False)

    assert set(results) == {
        f"test_{name}" for name in (*BINARY_CLASSIFICATION_METRICS, "loss")
    }


def test_the_injected_optimizer_gets_the_trials_hyperparameters(
    trained: tuple[L.Trainer, Architecture],
) -> None:
    """AdamW from the components, with the Trial's learning rate and its fallback."""
    trainer, _ = trained
    [optimizer] = trainer.optimizers

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.defaults["lr"] == LEARNING_RATE
    assert optimizer.defaults["weight_decay"] == adamw().params["weight_decay"]


def test_the_injected_loss_is_the_one_trained_on(tmp_path: pathlib.Path) -> None:
    """Swapping the Loss component changes what training minimises."""
    calls = []

    def counting_loss(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        calls.append(tuple(outputs.shape))
        return bce_with_logits().compute(outputs, targets)

    components = TrainingComponents(
        loss=Loss(name="counting", version=1, params={}, compute=counting_loss),
        optimizer=adamw(),
        metrics=binary_classification_metrics(),
    )
    model = BaselineCNN(input_shape=SHAPE, num_outputs=1, components=components)
    _trainer(tmp_path).fit(model, train_dataloaders=_loader())

    assert calls == [(4, 1), (4, 1)]


def test_a_checkpoint_round_trips_with_its_input_shape(
    trained: tuple[L.Trainer, Architecture], tmp_path: pathlib.Path
) -> None:
    """load_from_checkpoint rebuilds the same network, input shape as plain ints."""
    trainer, model = trained
    path = tmp_path / "model.ckpt"
    trainer.save_checkpoint(path)

    loaded = BaselineCNN.load_from_checkpoint(path).eval()
    batch = torch.randn(4, *SHAPE)
    with torch.no_grad():
        expected = model.eval()(batch)
        actual = loaded(batch)

    assert loaded.hparams.input_shape == list(SHAPE)
    assert all(type(size) is int for size in loaded.hparams.input_shape)
    assert loaded.hparams.hidden_size == HIDDEN_SIZE
    torch.testing.assert_close(actual, expected)


def test_a_model_loaded_without_components_cannot_train(
    trained: tuple[L.Trainer, Architecture], tmp_path: pathlib.Path
) -> None:
    """Predicting needs no components; training says to pass them."""
    trainer, _ = trained
    path = tmp_path / "model.ckpt"
    trainer.save_checkpoint(path)
    loaded = BaselineCNN.load_from_checkpoint(path)

    with pytest.raises(RuntimeError, match="components="):
        loaded.configure_optimizers()
    assert BaselineCNN.load_from_checkpoint(path, components=COMPONENTS).components


def test_a_network_giving_the_wrong_output_count_is_refused() -> None:
    """The shape contract is checked when the Architecture is built."""
    with pytest.raises(ValueError, match=r"not \(3,\)"):
        WrongWidth(input_shape=(5,), num_outputs=3)


def test_an_unknown_hyperparameter_is_refused() -> None:
    """A misspelt hyperparameter raises instead of being silently dropped."""
    with pytest.raises(TypeError, match="hiden_size"):
        BaselineCNN(input_shape=SHAPE, num_outputs=1, hiden_size=64)


def test_from_config_ignores_trainer_settings() -> None:
    """A Trial's config holds trainer settings that do not reach the constructor."""
    config = {"input_shape": SHAPE, "num_outputs": 1, "max_epochs": 3, "batch_size": 16}

    model = BaselineCNN.from_config(config)

    assert "max_epochs" not in model.hparams
    assert model.hparams.batch_size == config["batch_size"]


def test_the_required_declarations_come_from_the_base_class() -> None:
    """The class attributes without a default are the ones to declare."""
    assert set(Architecture.required_declarations()) == {
        "name",
        "unit",
        "input_rank",
        "search_space",
    }
