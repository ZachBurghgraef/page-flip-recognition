"""page-flip's first three Dataset Variants (#6, ADR 0002).

Drawing, finalizing and loading variants are the ML Framework's, tested in
packages/ml-framework/tests. These tests cover page-flip's variant specs and its
build command, on a noise tree in page-flip's layout, and the real Source
Dataset's flags when it is present (skipped otherwise).
"""

import os
import pathlib

import pytest
import torch
from ml_framework.profile import SetName, Unit
from ml_framework.project_store import ProjectStore
from ml_framework.testing import write_noise_images
from mlflow import MlflowClient

from page_flip_recognition import paths
from page_flip_recognition.dataset_variants import (
    CLASSES,
    VARIANTS,
    build_variants,
    draft_variants,
    main,
)

SOURCE_DATASET = pathlib.Path(
    os.environ.get("PAGE_FLIP_SOURCE_DATASET", paths.REPO_ROOT / "data/raw/images")
)
# 30 Recordings of ten Frames per label: 300 Frames, so 70/10/20's Validation
# set expects 30 of each label, enough for page-flip's PROFILE_POLICY.
RECORDINGS_PER_LABEL = 30
FRAMES_PER_RECORDING = 10
VARIANT_NAMES = ["frame-holdout-testing", "frame-grouped", "recording-grouped"]


@pytest.fixture(scope="module")
def source_root(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Write the noise Recordings, each with its last Frame in the Wave `testing`.

    Every Recording spans both Waves, as almost all of the provider's do.
    """
    root = tmp_path_factory.mktemp("source")
    write_noise_images(
        root,
        [
            f"{wave}/{folder}/{recording:04d}_{frame:09d}.jpg"
            for folder in ("flip", "notflip")
            for recording in range(RECORDINGS_PER_LABEL)
            for frame in range(1, FRAMES_PER_RECORDING + 1)
            for wave in ["testing" if frame == FRAMES_PER_RECORDING else "training"]
        ],
    )
    return root


def test_the_three_variants_are_chosen_explicitly() -> None:
    """Units, Holdout, opt-ins and Split Strategy, as ADR 0002 lists."""
    assert [
        (
            s.name,
            s.unit,
            s.holdout,
            s.allow_leaking,
            s.allow_unviable_strategy,
            s.strategy.name,
        )
        for s in VARIANTS
    ] == [
        ("frame-holdout-testing", Unit.ITEM, ("testing",), True, False, "70:10"),
        ("frame-grouped", Unit.ITEM, None, False, False, "70/10/20"),
        ("recording-grouped", Unit.GROUP, None, False, True, "60/20/20"),
    ]


def test_only_the_holdout_variant_leaks(
    source_root: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Every Recording spans both Waves, so a Holdout of `testing` splits them all."""
    variants = draft_variants(source_root, tmp_path / "item-store", embed=None)

    assert [v.flags["leaking"] for v in variants] == [True, False, False]
    holdout = variants[0].manifest
    assert ((holdout["set"] == "test") == (holdout["wave"] == "testing")).all()


def test_building_finalizes_all_three_into_the_project_store(
    source_root: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """One `datasets` run each, with each Manifest kept under its hash."""
    store = ProjectStore(tmp_path / "projects" / "page-flip")

    variants = build_variants(source_root, tmp_path / "item-store", store, embed=None)

    client = MlflowClient(tracking_uri=store.tracking_uri)
    runs = [client.get_run(v.run_id) for v in variants]
    assert [run.info.run_name for run in runs] == VARIANT_NAMES
    assert [run.data.tags["leaking"] for run in runs] == ["true", "false", "false"]
    assert [run.data.tags["unit"] for run in runs] == ["item", "item", "group"]
    assert all((store.variants / f"{v.manifest_hash}.csv").is_file() for v in variants)


def test_building_again_finalizes_nothing_twice(
    source_root: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The build command can be rerun: unchanged variants keep their runs."""
    store = ProjectStore(tmp_path / "store")
    item_store = tmp_path / "item-store"
    first = build_variants(source_root, item_store, store, embed=None)

    again = build_variants(source_root, item_store, store, embed=None)

    assert [v.run_id for v in again] == [v.run_id for v in first]


def test_a_frame_variant_serves_flip_as_the_positive_class(
    source_root: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """One `testing` Frame per Recording in the Holdout's Test set, half Flip."""
    item_store = tmp_path / "item-store"
    holdout, *_ = build_variants(
        source_root, item_store, ProjectStore(tmp_path / "store"), embed=None
    )

    test = holdout.torch_dataset(
        SetName.TEST,
        item_store_root=item_store,
        pipeline=lambda _path: torch.zeros(1),
        classes=CLASSES,
    )

    assert sorted(test.labels) == [0] * RECORDINGS_PER_LABEL + [1] * (
        RECORDINGS_PER_LABEL
    )


def test_the_command_line_prints_each_variants_run(
    source_root: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`python -m page_flip_recognition.dataset_variants` on the noise tree."""
    main(
        [
            str(source_root),
            "--item-store-root",
            str(tmp_path / "item-store"),
            "--project-store-root",
            str(tmp_path / "store"),
            "--untrained-weights",
        ]
    )

    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines] == VARIANT_NAMES
    assert "leaking=True" in lines[0]
    assert lines[0].endswith("[recommended_split=70:10, recommended_k=8]")
    assert lines[1].endswith("[recommended_split=70/10/20, recommended_k=8]")


@pytest.mark.integration
@pytest.mark.skipif(
    not SOURCE_DATASET.is_dir(), reason=f"no Source Dataset at {SOURCE_DATASET}"
)
def test_the_real_variants_flags(tmp_path: pathlib.Path) -> None:
    """115 of 117 Recordings span both Waves (ADR 0002); Recordings are imbalanced."""
    variants = draft_variants(SOURCE_DATASET, tmp_path / "item-store", embed=None)

    flags = {v.spec.name: v.flags for v in variants}
    assert [flags[name]["leaking"] for name in VARIANT_NAMES] == [True, False, False]
    assert len(variants[0].profile.leaking_groups) == 115  # noqa: PLR2004
    assert [flags[name]["imbalanced"] for name in VARIANT_NAMES] == [
        False,
        False,
        True,
    ]


def test_a_dry_run_drafts_and_prints_flags_without_finalizing(
    source_root: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A person sees each draft's flags; no Project store is written."""
    store_root = tmp_path / "store"

    main(
        [
            str(source_root),
            "--item-store-root",
            str(tmp_path / "item-store"),
            "--project-store-root",
            str(store_root),
            "--untrained-weights",
            "--dry-run",
        ]
    )

    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines] == VARIANT_NAMES
    assert all(": draft (" in line for line in lines)
    assert "allow_unviable_strategy=True" in lines[2]
    # Advice only: 70/10/20 folds 7:1 (k=8), 60/20/20 folds 3:1 (k=4).
    assert lines[1].endswith("[recommended_split=70/10/20, recommended_k=8]")
    assert lines[2].endswith("[recommended_split=70/10/20, recommended_k=4]")
    assert not store_root.exists()
