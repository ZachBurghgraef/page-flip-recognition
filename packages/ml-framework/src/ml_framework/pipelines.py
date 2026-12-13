"""Image Data Pipelines: ordered, versioned Pipeline Stages.

The Project chooses the stages. `DataPipeline(stages).build()` runs a blank
Item through them to compute the output shape, the input shape every
Architecture fed by the pipeline must accept, and rejects any Augmentation that
would change it. The built pipeline's `training` and `evaluation` variants take
an Item's path and return a float tensor of (channels, height, width).
"""

import copy
import dataclasses
import enum
import hashlib
import json
import pathlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch


class Channels(enum.IntEnum):
    """How many colour channels a pipeline's output tensor has."""

    GRAYSCALE = 1
    RGB = 3


@dataclasses.dataclass(frozen=True)
class ImageShape:
    """The size and channels of every image a Data Pipeline outputs."""

    height: int
    width: int
    channels: Channels

    def __post_init__(self) -> None:
        """Read a plain channel count as Channels, refusing any other count."""
        object.__setattr__(self, "channels", Channels(self.channels))

    @property
    def tensor_shape(self) -> tuple[int, int, int]:
        """Return the per-example tensor shape, (channels, height, width).

        This is the `input_shape` an Architecture is built from.
        """
        return (int(self.channels), self.height, self.width)


class StageKind(enum.StrEnum):
    """What a Pipeline Stage does, which decides where it runs and what it may do.

    SOURCE reads one Item from disk. PREPROCESSING is fixed and may change the
    shape. AUGMENTATION is random, runs in training only and must keep the shape.
    """

    SOURCE = "source"
    PREPROCESSING = "preprocessing"
    AUGMENTATION = "augmentation"


@dataclasses.dataclass(frozen=True)
class PipelineStage:
    """One independently versioned step of a Data Pipeline.

    `run` takes an Item's path (for a SOURCE) or an image array (for any other
    kind) and returns an image array. A SOURCE also gives `blank_item`, which
    returns a blank decoded Item of a given height and width: the pipeline runs
    blank Items of two sizes to compute its output shape without data.
    An AUGMENTATION may give `run_always`, which applies it with certainty, so
    the shape check at build time can't miss a stage that skipped by chance,
    and `reseed`, which restarts its random draws from a seed, so a seeded run
    augments the same way every time (`BuiltPipeline.training`).
    """

    name: str
    version: int
    kind: StageKind
    params: Mapping[str, object]
    run: Callable[[Any], np.ndarray] = dataclasses.field(compare=False)
    blank_item: Callable[[int, int], np.ndarray] | None = dataclasses.field(
        default=None, compare=False
    )
    run_always: Callable[[np.ndarray], np.ndarray] | None = dataclasses.field(
        default=None, compare=False
    )
    reseed: Callable[[int], None] | None = dataclasses.field(
        default=None, compare=False
    )


def _decode_rgb(path: pathlib.Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        msg = f"Failed to load image at: {path}"
        raise FileNotFoundError(msg)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _blank_rgb(height: int, width: int) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def image_source() -> PipelineStage:
    """Return the SOURCE that reads an image Item from its path as an RGB array."""
    return PipelineStage(
        name="image_source",
        version=1,
        kind=StageKind.SOURCE,
        params={},
        run=_decode_rgb,
        blank_item=_blank_rgb,
    )


def _require_json(key: str, value: object) -> None:
    try:
        json.dumps(value)
    except (TypeError, ValueError) as error:
        msg = f"Stage param {key!r} = {value!r} is not JSON: {error}"
        raise TypeError(msg) from error


@dataclasses.dataclass(frozen=True)
class _RunTransform:
    """Run one Albumentations transform on an image array.

    A module-level class, not a closure, so stages pickle into DataLoader
    workers however they are started (spawn, forkserver or fork).
    """

    transform: A.BasicTransform

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return self.transform(image=image)["image"]


def albumentations_stage(
    transform: type[A.BasicTransform],
    *,
    kind: StageKind,
    version: int,
    name: str | None = None,
    **params: object,
) -> PipelineStage:
    """Return a stage that runs one Albumentations transform built from `params`.

    The same `params` build the transform and describe the stage, so what runs
    and what is recorded cannot drift apart. Raise TypeError if any param is not
    JSON, since the pipeline's description and hash are.
    """
    for key, value in params.items():
        _require_json(key, value)
    built = transform(**params)
    always = copy.deepcopy(built)
    always.p = 1.0
    return PipelineStage(
        name=name or transform.__name__,
        version=version,
        kind=kind,
        params=params,
        run=_RunTransform(built),
        run_always=_RunTransform(always),
        # Albumentations transforms draw from generators of their own, which
        # no global seed reaches.
        reseed=built.set_random_seed,
    )


def grayscale() -> PipelineStage:
    """Return the PREPROCESSING stage that keeps one grey channel."""
    return albumentations_stage(
        A.ToGray,
        kind=StageKind.PREPROCESSING,
        version=1,
        name="grayscale",
        num_output_channels=1,
        p=1.0,
    )


def resize(*, height: int, width: int) -> PipelineStage:
    """Return the PREPROCESSING stage that resizes to `height` by `width`."""
    return albumentations_stage(
        A.Resize,
        kind=StageKind.PREPROCESSING,
        version=1,
        name="resize",
        height=height,
        width=width,
    )


def normalize(*, mean: float, std: float) -> PipelineStage:
    """Return the PREPROCESSING stage that scales pixels to (x / 255 - mean) / std."""
    return albumentations_stage(
        A.Normalize,
        kind=StageKind.PREPROCESSING,
        version=1,
        name="normalize",
        mean=mean,
        std=std,
    )


def _with_channel_axis(image: np.ndarray) -> np.ndarray:
    return image[:, :, np.newaxis] if image.ndim == 2 else image  # noqa: PLR2004


def _shape_of(image: np.ndarray) -> ImageShape:
    height, width, channels = _with_channel_axis(image).shape
    return ImageShape(height=height, width=width, channels=channels)


def _to_tensor(image: np.ndarray) -> torch.Tensor:
    channels_first = _with_channel_axis(image).transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(channels_first)).float()


@dataclasses.dataclass(frozen=True)
class BuiltPipeline:
    """A Data Pipeline ready to run, with the shape of every tensor it outputs.

    Both variants take an Item's path and return a float tensor of
    (channels, height, width) matching `output_shape`.
    """

    output_shape: ImageShape
    stages: tuple[PipelineStage, ...]
    # The torch seed this process last reseeded the Augmentations from.
    _seeded_from: list[int] = dataclasses.field(
        default_factory=list, init=False, compare=False, repr=False
    )

    def training(self, path: pathlib.Path) -> torch.Tensor:
        """Run every stage, Augmentations included: the variant that fits weights.

        The Augmentations are reseeded from torch's seed in this process,
        `torch.initial_seed()`, whenever it changes: in a DataLoader worker
        that is the worker's own seed, which the loader draws anew each
        epoch; in the main process it is the last `torch.manual_seed`, such
        as `seed_everything`'s. So a seeded run augments the same way every
        time, and no two workers or epochs repeat each other's draws.
        """
        self._reseed_augmentations()
        return self._run(path, self.stages)

    def _reseed_augmentations(self) -> None:
        seed = torch.initial_seed()
        if self._seeded_from == [seed]:
            return
        for position, stage in enumerate(self.stages):
            if stage.kind == StageKind.AUGMENTATION and stage.reseed is not None:
                stage.reseed(_stage_seed(seed, position))
        self._seeded_from[:] = [seed]

    def evaluation(self, path: pathlib.Path) -> torch.Tensor:
        """Run every stage but the Augmentations: for validation and prediction."""
        fixed = [s for s in self.stages if s.kind != StageKind.AUGMENTATION]
        return self._run(path, fixed)

    @staticmethod
    def _run(path: pathlib.Path, stages: Sequence[PipelineStage]) -> torch.Tensor:
        image: Any = path
        for stage in stages:
            image = stage.run(image)
        return _to_tensor(image)


def _stage_seed(seed: int, position: int) -> int:
    """Return the seed of the stage at `position`, unrelated to any other stage's."""
    state = np.random.SeedSequence([seed, position]).generate_state(1, np.uint64)
    return int(state[0])


class DataPipeline:
    """An ordered list of Pipeline Stages that turns an Item into a model input."""

    def __init__(self, stages: Sequence[PipelineStage]) -> None:
        """Keep the stages in order; the first must be the only SOURCE.

        Raise ValueError naming the problem if the list breaks that rule.
        """
        self.stages = tuple(stages)
        if not self.stages:
            msg = "A Data Pipeline with no stages can't read an Item: add a SOURCE"
            raise ValueError(msg)
        first, *rest = self.stages
        if first.kind != StageKind.SOURCE:
            msg = (
                f"The first stage {first.name!r} is {first.kind}, "
                "but a Data Pipeline must start with its SOURCE"
            )
            raise ValueError(msg)
        extra = [stage for stage in rest if stage.kind == StageKind.SOURCE]
        if extra:
            msg = (
                f"A second SOURCE {extra[0].name!r} follows the first; "
                "a Data Pipeline reads each Item with exactly one SOURCE"
            )
            raise ValueError(msg)

    def description(self) -> dict[str, list[dict[str, object]]]:
        """Return every stage's name, version, kind and params, in order, as JSON."""
        return {
            "stages": [
                {
                    "name": stage.name,
                    "version": stage.version,
                    "kind": str(stage.kind),
                    "params": dict(stage.params),
                }
                for stage in self.stages
            ]
        }

    @property
    def hash(self) -> str:
        """Return the SHA-256 of the description: equal only for equal declarations."""
        canonical = json.dumps(
            self.description(), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    def build(self) -> BuiltPipeline:
        """Run a blank Item through the stages to compute the output shape.

        Blank Items of two different sizes go in; both must come out the same
        shape, or the pipeline does not fix its output size. Raise ValueError if
        it doesn't, or if any AUGMENTATION changes the shape of its input.
        """
        shapes = {_shape_of(self._run_blank(size)) for size in _PROBE_SIZES}
        if len(shapes) > 1:
            msg = (
                "This pipeline does not fix its output size: blank Items of "
                f"{_PROBE_SIZES} came out as {sorted(map(str, shapes))}. "
                "Add a PREPROCESSING stage, such as resize, that sets one size"
            )
            raise ValueError(msg)
        [output_shape] = shapes
        return BuiltPipeline(output_shape=output_shape, stages=self.stages)

    def _run_blank(self, size: tuple[int, int]) -> np.ndarray:
        """Run a blank Item of (height, width) through the non-random stages."""
        source, *rest = self.stages
        image = source.blank_item(*size)
        for stage in rest:
            if stage.kind == StageKind.AUGMENTATION:
                _check_keeps_shape(stage, image)
            else:
                image = stage.run(image)
        return image


# Two blank Item sizes, (height, width), that differ in both height and width.
_PROBE_SIZES = ((32, 32), (48, 64))


def _check_keeps_shape(stage: PipelineStage, image: np.ndarray) -> None:
    augmented = (stage.run_always or stage.run)(image)
    if augmented.shape != image.shape:
        msg = (
            f"Augmentation stage {stage.name!r} changed the shape from "
            f"{image.shape} to {augmented.shape}; an Augmentation must keep it"
        )
        raise ValueError(msg)
