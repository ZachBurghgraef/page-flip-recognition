"""A Data Pipeline computes its output shape from its versioned Pipeline Stages."""

import dataclasses
import json
import pathlib
import pickle

import albumentations as A
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from ml_framework.datasets import LazyImageDataset
from ml_framework.pipelines import (
    Channels,
    DataPipeline,
    ImageShape,
    StageKind,
    albumentations_stage,
    grayscale,
    image_source,
    normalize,
    resize,
)
from ml_framework.testing import write_noise_images


def test_the_output_shape_comes_from_the_preprocessing_stages() -> None:
    """Grayscale then a 24x40 resize gives one channel of 24 rows and 40 columns."""
    pipeline = DataPipeline(
        [
            image_source(),
            grayscale(),
            resize(height=24, width=40),
            normalize(mean=0.5, std=0.5),
        ]
    )

    built = pipeline.build()

    assert built.output_shape == ImageShape(
        height=24, width=40, channels=Channels.GRAYSCALE
    )


def test_changing_the_resize_stage_alone_changes_the_output_shape() -> None:
    """Without grayscale the three RGB channels stay; the size follows the resize."""
    pipeline = DataPipeline(
        [image_source(), resize(height=7, width=5), normalize(mean=0.5, std=0.5)]
    )

    assert pipeline.build().output_shape == ImageShape(
        height=7, width=5, channels=Channels.RGB
    )


def test_an_augmentation_that_changes_the_shape_is_rejected_at_build_time() -> None:
    """Caught even with p=0, so chance never hides it; the error names the stage."""
    crop = albumentations_stage(
        A.CenterCrop,
        kind=StageKind.AUGMENTATION,
        version=1,
        name="never_run_crop",
        height=8,
        width=8,
        p=0.0,
    )
    pipeline = DataPipeline(
        [
            image_source(),
            resize(height=24, width=40),
            crop,
            normalize(mean=0.5, std=0.5),
        ]
    )

    with pytest.raises(ValueError, match=r"never_run_crop.*\(24, 40, 3\)"):
        pipeline.build()


def test_training_runs_the_augmentations_and_evaluation_never_does(
    tmp_path: pathlib.Path,
) -> None:
    """A certain mirror shows up in training only; both give (C, H, W) tensors."""
    [item] = write_noise_images(tmp_path, ["item.jpg"], size=(83, 61))
    mirror = albumentations_stage(
        A.HorizontalFlip, kind=StageKind.AUGMENTATION, version=1, p=1.0
    )
    built = DataPipeline(
        [
            image_source(),
            resize(height=24, width=40),
            mirror,
            normalize(mean=0.5, std=0.5),
        ]
    ).build()

    trained = built.training(item)
    evaluated = built.evaluation(item)

    assert tuple(evaluated.shape) == (3, 24, 40)
    assert evaluated.dtype.is_floating_point
    assert np.array_equal(trained.numpy(), evaluated.numpy()[:, :, ::-1])


def _declared(*, height: int = 24, mirror_p: float = 0.5) -> DataPipeline:
    mirror = albumentations_stage(
        A.HorizontalFlip, kind=StageKind.AUGMENTATION, version=1, p=mirror_p
    )
    return DataPipeline(
        [
            image_source(),
            resize(height=height, width=40),
            mirror,
            normalize(mean=0.5, std=0.5),
        ]
    )


def test_the_description_lists_every_stage_in_order_as_json() -> None:
    """Name, version, kind and params per stage, ready to log as a JSON artifact."""
    description = json.loads(json.dumps(_declared().description()))

    assert description == {
        "stages": [
            {"name": "image_source", "version": 1, "kind": "source", "params": {}},
            {
                "name": "resize",
                "version": 1,
                "kind": "preprocessing",
                "params": {"height": 24, "width": 40},
            },
            {
                "name": "HorizontalFlip",
                "version": 1,
                "kind": "augmentation",
                "params": {"p": 0.5},
            },
            {
                "name": "normalize",
                "version": 1,
                "kind": "preprocessing",
                "params": {"mean": 0.5, "std": 0.5},
            },
        ]
    }


def test_the_same_declaration_always_has_the_same_hash() -> None:
    """Two pipelines declared alike, built separately, share one hash."""
    assert _declared().hash == _declared().hash


@pytest.mark.parametrize(
    "changed",
    [
        _declared(height=25),
        _declared(mirror_p=0.4),
        DataPipeline(
            [
                image_source(),
                resize(height=24, width=40),
                albumentations_stage(
                    A.HorizontalFlip, kind=StageKind.AUGMENTATION, version=2, p=0.5
                ),
                normalize(mean=0.5, std=0.5),
            ]
        ),
    ],
    ids=["preprocessing param", "augmentation param", "augmentation version"],
)
def test_changing_any_stage_version_or_param_changes_the_hash(
    changed: DataPipeline,
) -> None:
    """Each changed declaration hashes differently from the original."""
    assert changed.hash != _declared().hash


def test_an_image_shape_only_has_grayscale_or_rgb_channels() -> None:
    """Two channels is neither, so the shape is refused when it is made."""
    with pytest.raises(ValueError, match="2"):
        ImageShape(height=24, width=40, channels=2)  # type: ignore[arg-type]


def test_a_shape_with_a_plain_channel_count_is_the_same_shape() -> None:
    """`channels=1` is read as GRAYSCALE, so either spelling names one shape."""
    assert ImageShape(height=8, width=8, channels=1) == ImageShape(  # type: ignore[arg-type]
        height=8, width=8, channels=Channels.GRAYSCALE
    )


def _mirroring_pipeline() -> DataPipeline:
    mirror = albumentations_stage(
        A.HorizontalFlip, kind=StageKind.AUGMENTATION, version=1, p=1.0
    )
    return DataPipeline(
        [
            image_source(),
            grayscale(),
            resize(height=24, width=40),
            mirror,
            normalize(mean=0.5, std=0.5),
        ]
    )


def test_a_built_pipeline_survives_pickling_and_gives_the_same_tensors(
    tmp_path: pathlib.Path,
) -> None:
    """DataLoader workers get the pipeline by pickle, so a copy must run the same."""
    [item] = write_noise_images(tmp_path, ["item.jpg"], size=(83, 61))
    built = _mirroring_pipeline().build()

    copied = pickle.loads(pickle.dumps(built))  # noqa: S301 (our own bytes)

    assert copied.output_shape == built.output_shape
    assert torch.equal(copied.training(item), built.training(item))
    assert torch.equal(copied.evaluation(item), built.evaluation(item))


@pytest.mark.parametrize("context", ["spawn", "forkserver"])
def test_workers_started_without_fork_load_batches_of_the_output_shape(
    tmp_path: pathlib.Path, context: str
) -> None:
    """Spawn and forkserver workers (no fork) run both variants on noise Items."""
    items = write_noise_images(tmp_path, [f"{i}.jpg" for i in range(4)], size=(50, 30))
    built = _mirroring_pipeline().build()

    for variant in (built.training, built.evaluation):
        loader = DataLoader(
            LazyImageDataset(items, [0, 1, 0, 1], pipeline=variant),
            batch_size=2,
            num_workers=2,
            multiprocessing_context=context,
        )
        shapes = [tuple(images.shape) for images, _ in loader]

        assert shapes == [(2, 1, 24, 40), (2, 1, 24, 40)]


@pytest.mark.parametrize(
    ("stages", "problem"),
    [
        ([], "no stages"),
        (
            [resize(height=8, width=8), normalize(mean=0.5, std=0.5)],
            "first stage 'resize'",
        ),
        ([image_source(), image_source()], "second SOURCE 'image_source'"),
    ],
    ids=["empty", "source not first", "two sources"],
)
def test_a_stage_list_without_exactly_one_leading_source_is_refused(
    stages: list, problem: str
) -> None:
    """The list is checked when the pipeline is declared, and the error says why."""
    with pytest.raises(ValueError, match=problem):
        DataPipeline(stages)


def test_a_pipeline_whose_output_size_follows_the_item_size_is_refused() -> None:
    """With no resize, the output is as big as each Item, so there is no one shape."""
    pipeline = DataPipeline([image_source(), grayscale(), normalize(mean=0.5, std=0.5)])

    with pytest.raises(ValueError, match="does not fix its output size"):
        pipeline.build()


def _brighten(image: np.ndarray, **_: object) -> np.ndarray:
    return image


@pytest.mark.parametrize(
    ("declare", "param"),
    [
        (
            lambda: albumentations_stage(
                A.Lambda, kind=StageKind.PREPROCESSING, version=1, image=_brighten
            ),
            "image",
        ),
        (lambda: resize(height=np.int64(24), width=40), "height"),
    ],
    ids=["function param", "numpy int param"],
)
def test_a_stage_whose_params_are_not_json_is_refused_when_declared(
    declare: object, param: str
) -> None:
    """The hash and description need JSON params, so the error comes up front."""
    with pytest.raises(TypeError, match=f"{param!r}.*JSON"):
        declare()  # type: ignore[operator]


def test_an_image_shape_converts_to_a_channels_first_tensor_shape() -> None:
    """What an Architecture is built from: (channels, height, width), plain ints."""
    shape = ImageShape(height=24, width=40, channels=Channels.RGB)

    assert shape.tensor_shape == (3, 24, 40)
    assert all(type(size) is int for size in shape.tensor_shape)


def _rotating() -> DataPipeline:
    return DataPipeline(
        [
            image_source(),
            resize(height=24, width=40),
            albumentations_stage(
                A.Rotate, kind=StageKind.AUGMENTATION, version=1, limit=90, p=1.0
            ),
            normalize(mean=0.5, std=0.5),
        ]
    )


def test_augmentations_follow_torchs_seed_in_this_process(
    tmp_path: pathlib.Path,
) -> None:
    """The same torch seed augments the same way, a new one differently."""
    [item] = write_noise_images(tmp_path, ["item.jpg"], size=(83, 61))

    def draws(seed: int) -> list[torch.Tensor]:
        built = _rotating().build()
        torch.manual_seed(seed)
        return [built.training(item) for _ in range(3)]

    first, again, other = draws(1), draws(1), draws(2)

    assert all(torch.equal(a, b) for a, b in zip(first, again, strict=True))
    assert not torch.equal(first[0], other[0])
    assert not torch.equal(first[0], first[1])  # draws go on, not restart


def test_each_loader_worker_augments_from_its_own_seed(tmp_path: pathlib.Path) -> None:
    """Two workers reading the same Item differ; the same seed repeats both."""
    [item] = write_noise_images(tmp_path, ["item.jpg"], size=(83, 61))
    dataset = LazyImageDataset([item, item], [0, 0], _rotating().build().training)

    def batches() -> list[torch.Tensor]:
        torch.manual_seed(0)
        loader = DataLoader(dataset, batch_size=1, num_workers=2)
        return [features for features, _labels in loader]

    first, again = batches(), batches()

    assert not torch.equal(first[0], first[1])
    assert all(torch.equal(a, b) for a, b in zip(first, again, strict=True))


def test_each_augmentation_gets_a_seed_of_its_own(tmp_path: pathlib.Path) -> None:
    """Two identical stages from one torch seed don't draw in lockstep."""
    [item] = write_noise_images(tmp_path, ["item.jpg"], size=(83, 61))
    seeds: list[int] = []
    mirror = albumentations_stage(
        A.HorizontalFlip, kind=StageKind.AUGMENTATION, version=1, p=0.5
    )
    recorded = dataclasses.replace(mirror, reseed=seeds.append)
    built = DataPipeline(
        [image_source(), resize(height=24, width=40), recorded, recorded]
    ).build()

    torch.manual_seed(0)
    built.training(item)

    assert len(seeds) == len(set(seeds)) == 2  # noqa: PLR2004
