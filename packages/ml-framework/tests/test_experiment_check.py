"""`check()`: one real batch of a declared Experiment, forward, on a fixture variant."""

import pathlib
from fractions import Fraction
from typing import Any

import pandas as pd
import pytest
from mlflow import MlflowClient
from torch import nn

from ml_framework.architectures import (
    ARCHITECTURES,
    Architecture,
    Choice,
    FloatRange,
    SearchSpace,
    load_architectures,
)
from ml_framework.experiments import (
    CheckError,
    CheckResult,
    ChoiceBounds,
    DataPipelineDeclaration,
    ExperimentDeclaration,
    GrayscaleStage,
    ImageSourceStage,
    NormalizeStage,
    ResizeStage,
    StudySettings,
    TrainingSettings,
    VariantMismatchError,
    check,
    smoke_check,
)
from ml_framework.item_store import store_item
from ml_framework.profile import SetName, SplitStrategy, Unit
from ml_framework.project_store import ProjectStore
from ml_framework.testing import write_noise_images
from ml_framework.variants import DatasetVariant, VariantSpec, VariantStoreError

load_architectures()  # registers baseline_cnn
CLASSES = ("a", "b")
SEVENTY_TEN_TWENTY = SplitStrategy(
    name="70/10/20",
    shares={
        SetName.TRAINING: Fraction(7, 10),
        SetName.VALIDATION: Fraction(1, 10),
        SetName.TEST: Fraction(2, 10),
    },
)


class RankTwoNet(Architecture):
    """Takes (height, width) examples, so a (channels, height, width) one is wrong."""

    name = "test_rank_two_net"
    unit = Unit.ITEM
    input_rank = 2
    search_space = SearchSpace(learning_rate=FloatRange(1e-4, 1e-2, log=True))

    def build_network(
        self, input_shape: tuple[int, ...], num_outputs: int
    ) -> nn.Module:
        """Return a flatten and one linear layer."""
        height, width = input_shape
        return nn.Sequential(nn.Flatten(), nn.Linear(height * width, num_outputs))


class ColourNet(Architecture):
    """Expects three colour channels whatever the input shape says."""

    name = "test_colour_net"
    unit = Unit.ITEM
    input_rank = 3
    search_space = SearchSpace(learning_rate=FloatRange(1e-4, 1e-2, log=True))

    def build_network(
        self, input_shape: tuple[int, ...], num_outputs: int
    ) -> nn.Module:
        """Return a three-channel conv, a pool and one linear layer."""
        del input_shape
        return nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(4, num_outputs),
        )


class ChannelsNet(Architecture):
    """Expects `channels` input channels: three by default, one also offered."""

    name = "test_channels_net"
    unit = Unit.ITEM
    input_rank = 3
    search_space = SearchSpace(channels=Choice([3, 1]))

    def build_network(
        self, input_shape: tuple[int, ...], num_outputs: int, channels: int = 3
    ) -> nn.Module:
        """Return a conv taking `channels`, a pool and one linear layer."""
        del input_shape
        return nn.Sequential(
            nn.Conv2d(channels, 4, kernel_size=3),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(4, num_outputs),
        )


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Finalize an Item-unit and a Group-unit 70/10/20 variant of noise images.

    Twenty Groups of three 40x30 images, alternating labels `a` and `b`.
    """
    root = tmp_path_factory.mktemp("check")
    item_store = root / "item-store"
    paths = write_noise_images(
        root / "received",
        [f"g{g:02d}/{i}.jpg" for g in range(20) for i in range(3)],
        size=(40, 30),
    )
    manifest = pd.DataFrame(
        [
            {
                "file_hash": store_item(path, item_store),
                "label": CLASSES[int(path.parent.name[1:]) % 2],
                "group": path.parent.name,
                "wave": "early",
            }
            for path in paths
        ]
    )
    store = ProjectStore(root / "project")
    run_ids = {}
    for unit in Unit:
        variant = DatasetVariant(
            manifest,
            VariantSpec(name=str(unit), unit=unit, strategy=SEVENTY_TEN_TWENTY, seed=0),
        )
        run_ids[unit] = variant.finalize(store, item_store)
    return {"store": store, "item_store": item_store, "run_ids": run_ids}


def _declare(
    run_id: str,
    architecture: str = "baseline_cnn",
    **overrides: Any,  # noqa: ANN401
) -> ExperimentDeclaration:
    return ExperimentDeclaration(
        **overrides,
        project="demo",
        name="noise",
        dataset_run_id=run_id,
        data_pipeline=DataPipelineDeclaration(
            stages=(
                ImageSourceStage(),
                GrayscaleStage(),
                ResizeStage(height=16, width=16),
                NormalizeStage(mean=0.5, std=0.5),
            )
        ),
        architecture=architecture,
        study=StudySettings(n_trials=1, objective="f1", direction="maximize"),
        cross_validation=None,
        training=TrainingSettings(max_epochs=1, early_stopping_patience=1),
    )


def _check(stores: dict[str, Any], declaration: ExperimentDeclaration) -> CheckResult:
    return check(
        declaration,
        store=stores["store"],
        item_store_root=stores["item_store"],
        classes=CLASSES,
        num_outputs=1,
    )


def test_check_passes_one_real_batch_forward(stores: dict[str, Any]) -> None:
    """Two grayscale 16x16 Items in, one output each out."""
    result = _check(stores, _declare(stores["run_ids"][Unit.ITEM]))

    assert result == CheckResult(
        input_shape=(1, 16, 16), batch_shape=(2, 1, 16, 16), output_shape=(2, 1)
    )


def test_check_trains_nothing(stores: dict[str, Any]) -> None:
    """No run or experiment is added to the store: check is not a Study."""
    client = MlflowClient(tracking_uri=stores["store"].tracking_uri)

    def runs() -> list[str]:
        experiments = [e.experiment_id for e in client.search_experiments()]
        return sorted(run.info.run_id for run in client.search_runs(experiments))

    before = runs()
    _check(stores, _declare(stores["run_ids"][Unit.ITEM]))

    assert runs() == before


def test_check_refuses_a_run_that_is_not_a_finalized_variant(
    stores: dict[str, Any],
) -> None:
    """A run ID the store doesn't hold fails before anything is built."""
    with pytest.raises(VariantStoreError, match="holds no run " + "0" * 32):
        _check(stores, _declare("0" * 32))


def test_check_refuses_a_variant_that_does_not_fit(stores: dict[str, Any]) -> None:
    """An Item-unit Architecture on a Group-unit variant."""
    with pytest.raises(VariantMismatchError, match="takes the item Unit"):
        _check(stores, _declare(stores["run_ids"][Unit.GROUP]))


@pytest.mark.parametrize(
    ("architecture", "problem"),
    [
        (RankTwoNet, r"takes inputs of rank 2 per example, got shape \(1, 16, 16\)"),
        (ColourNet, "expected input.* to have 3 channels, but got 1 channels"),
    ],
)
def test_check_fails_clearly_when_the_shapes_do_not_match(
    stores: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    architecture: type[Architecture],
    problem: str,
) -> None:
    """The error names the Architecture, the pipeline's shape and what went wrong."""
    monkeypatch.setitem(ARCHITECTURES, architecture.name, architecture)
    declaration = _declare(stores["run_ids"][Unit.ITEM], architecture.name)

    with pytest.raises(CheckError, match=problem) as error:
        _check(stores, declaration)

    assert f"Building Architecture {architecture.name!r}" in str(error.value)
    assert "output shape (1, 16, 16) with 1 outputs" in str(error.value)


def test_a_missing_store_fails_as_a_variant_store_error(
    stores: dict[str, Any], tmp_path: pathlib.Path
) -> None:
    """A store whose Manifest is gone can't serve the variant."""
    store: ProjectStore = stores["store"]
    copy = ProjectStore(tmp_path / "copy")
    copy.root.mkdir()
    (copy.root / "mlflow.db").write_bytes((store.root / "mlflow.db").read_bytes())

    with pytest.raises(VariantStoreError, match="No Manifest"):
        check(
            _declare(stores["run_ids"][Unit.ITEM]),
            store=copy,
            item_store_root=stores["item_store"],
            classes=CLASSES,
            num_outputs=1,
        )


def test_check_builds_within_the_narrowed_search_space(
    stores: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A default the declaration narrows away is not the network checked."""
    monkeypatch.setitem(ARCHITECTURES, ChannelsNet.name, ChannelsNet)
    run_id = stores["run_ids"][Unit.ITEM]

    with pytest.raises(CheckError, match="to have 3 channels"):
        _check(stores, _declare(run_id, ChannelsNet.name))

    narrowed = {"channels": ChoiceBounds(options=(1,))}
    result = _check(stores, _declare(run_id, ChannelsNet.name, search_space=narrowed))

    assert result.output_shape == (2, 1)


class WordWidthNet(ChannelsNet):
    """Offers a width no layer can take, so building raises TypeError."""

    name = "test_word_width_net"
    search_space = SearchSpace(channels=Choice(["one"]))


@pytest.fixture
def two_items(tmp_path: pathlib.Path) -> list[pathlib.Path]:
    """Two 40x30 noise images, with no Dataset Variant or store."""
    return write_noise_images(tmp_path, ["a.jpg", "b.jpg"], size=(40, 30))


def test_smoke_check_needs_no_dataset_variant(two_items: list[pathlib.Path]) -> None:
    """Its run ID names no store: only the Items given are read."""
    result = smoke_check(_declare("0" * 32), two_items, num_outputs=2)

    assert result == CheckResult(
        input_shape=(1, 16, 16), batch_shape=(2, 1, 16, 16), output_shape=(2, 2)
    )


def test_smoke_check_reports_any_build_error_as_a_check_error(
    two_items: list[pathlib.Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A TypeError from building the network too, naming the point built."""
    monkeypatch.setitem(ARCHITECTURES, WordWidthNet.name, WordWidthNet)

    with pytest.raises(CheckError, match=r"at \{'channels': 'one'\}"):
        smoke_check(_declare("0" * 32, WordWidthNet.name), two_items, num_outputs=1)


def test_smoke_check_reports_an_item_the_pipeline_cannot_read(
    tmp_path: pathlib.Path,
) -> None:
    """An Item that isn't an image fails the training variant first."""
    item = tmp_path / "not-an-image.jpg"
    item.write_text("text")

    with pytest.raises(CheckError, match="training variant failed"):
        smoke_check(_declare("0" * 32), [item], num_outputs=1)


def test_smoke_check_needs_an_item() -> None:
    """No Items is no batch."""
    with pytest.raises(CheckError, match="at least one Item"):
        smoke_check(_declare("0" * 32), [], num_outputs=1)
