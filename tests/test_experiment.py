"""page-flip's Experiment declarations (#9, ADR 0004).

The declaration models, `validate_variant` and `check` are the ML Framework's,
tested in packages/ml-framework/tests. These tests cover page-flip's
`Experiment`, the files under `experiments/` (parsed with no data, as CI will),
and `check` through page-flip's classes and outputs on a noise variant.
"""

import json
import os
import pathlib
import shutil

import optuna
import pytest
from ml_framework.architectures import ARCHITECTURES
from ml_framework.experiments import CheckResult, ExperimentDeclaration
from ml_framework.profile import Unit
from ml_framework.project_store import ProjectStore
from ml_framework.testing import write_noise_images
from mlflow import MlflowClient
from pydantic import ValidationError

from page_flip_recognition import paths
from page_flip_recognition.dataset_variants import VARIANTS, build_variants
from page_flip_recognition.experiment import (
    ArchitectureName,
    Experiment,
    MetricName,
    Study,
    check,
    load,
    main,
    run_options,
)
from page_flip_recognition.training_components import TRAINING_COMPONENTS

EXPERIMENTS = sorted((paths.REPO_ROOT / "experiments").glob("*.py"))
EXAMPLE = paths.REPO_ROOT / "experiments" / "frame_grouped_baseline_cnn.py"
FRAME_GROUPED = next(spec for spec in VARIANTS if spec.name == "frame-grouped")


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda path: path.name)
def test_every_declaration_parses_with_no_data(path: pathlib.Path) -> None:
    """Loading only runs Pydantic: no store or Item is read."""
    declaration = load(path)

    assert declaration.project == "page-flip"
    assert type(declaration).model_validate_json(declaration.model_dump_json()) == (
        declaration
    )


def test_the_first_declaration_is_frames_split_by_recording_on_baseline_cnn() -> None:
    """Frame unit, frame-grouped's 70/10/20 with its Validation set, BaselineCNN."""
    declaration = load(EXAMPLE)

    assert declaration.architecture == "baseline_cnn"
    assert declaration.architecture_class().unit is Unit.ITEM
    assert declaration.cross_validation is None
    assert FRAME_GROUPED.unit is Unit.ITEM
    assert FRAME_GROUPED.holdout is None


def test_the_study_chooses_among_page_flips_metrics() -> None:
    """Accuracy, F1, precision and recall among them; the declaration chooses."""
    assert {"accuracy", "f1", "precision", "recall", "loss"} <= set(MetricName)
    study = Study(
        n_trials=1, objective="recall", direction="maximize", additional_metrics=["f1"]
    )
    assert study.objective == "recall"
    with pytest.raises(ValidationError, match="objective"):
        Study(n_trials=1, objective="r2", direction="maximize")


def test_the_architectures_offered_are_the_registered_ones() -> None:
    """The enum is fed by load_architectures, not written out."""
    assert sorted(ArchitectureName) == sorted(ARCHITECTURES)


def test_another_projects_declaration_is_refused(tmp_path: pathlib.Path) -> None:
    """A file must declare a page-flip Experiment."""
    other = load(EXAMPLE).model_dump(mode="json") | {"project": "other"}
    path = tmp_path / "other.py"
    path.write_text(
        "from ml_framework.experiments import ExperimentDeclaration\n"
        f"EXPERIMENT = ExperimentDeclaration.model_validate({other!r})\n"
    )

    with pytest.raises(TypeError, match="'other' Experiment"):
        load(path)


def test_the_project_is_page_flip() -> None:
    """`project` defaults to, and only accepts, page-flip."""
    fields = load(EXAMPLE).model_dump()

    with pytest.raises(ValidationError, match="project"):
        Experiment.model_validate(fields | {"project": "other"})


def test_the_schema_command_prints_the_json_schema(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`python -m page_flip_recognition.experiment schema`, for a web client."""
    main(["schema"])

    schema = json.loads(capsys.readouterr().out)
    assert schema["title"] == "Experiment"
    assert schema["$defs"]["ArchitectureName"]["enum"] == sorted(ARCHITECTURES)


@pytest.fixture(scope="module")
def frame_grouped(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[ProjectStore, pathlib.Path, str]:
    """Finalize frame-grouped from noise Recordings; return the stores and run ID.

    30 Recordings of ten Frames per label, so 70/10/20 is viable under
    page-flip's Dataset Profile policy.
    """
    root = tmp_path_factory.mktemp("experiment")
    write_noise_images(
        root / "source",
        [
            f"training/{folder}/{recording:04d}_{frame:09d}.jpg"
            for folder in ("flip", "notflip")
            for recording in range(30)
            for frame in range(1, 11)
        ],
    )
    store = ProjectStore(root / "store")
    item_store = root / "item-store"
    [variant] = build_variants(
        root / "source", item_store, store, embed=None, specs=[FRAME_GROUPED]
    )
    assert variant.run_id is not None
    return store, item_store, variant.run_id


def test_check_runs_the_declared_experiment_on_a_noise_variant(
    frame_grouped: tuple[ProjectStore, pathlib.Path, str],
) -> None:
    """One batch of two 512x512 grayscale Frames gives one Flip logit each."""
    store, item_store, run_id = frame_grouped
    declaration = load(EXAMPLE).model_copy(update={"dataset_run_id": run_id})

    result = check(declaration, store=store, item_store_root=item_store)

    assert result == CheckResult(
        input_shape=(1, 512, 512), batch_shape=(2, 1, 512, 512), output_shape=(2, 1)
    )


def test_the_check_command_checks_each_file(
    frame_grouped: tuple[ProjectStore, pathlib.Path, str],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`python -m page_flip_recognition.experiment check FILE`, on its own stores.

    It declares 5 folds on 70/10/20: that runs, with k=8 recommended.
    """
    store, item_store, run_id = frame_grouped
    declared = load(EXAMPLE).model_dump(mode="json") | {
        "dataset_run_id": run_id,
        "cross_validation": {"k": 5},
    }
    path = tmp_path / "noise.py"
    path.write_text(
        "from page_flip_recognition.experiment import Experiment\n"
        f"EXPERIMENT = Experiment.model_validate({declared!r})\n"
    )

    main(
        [
            "check",
            str(path),
            "--project-store-root",
            str(store.root),
            "--item-store-root",
            str(item_store),
        ]
    )

    assert capsys.readouterr().out == (
        f"{path}: ok, input (1, 512, 512), batch (2, 1, 512, 512) -> (2, 1)\n"
        "  recommended: k=8 would fold Training:Validation as Split Strategy "
        "'70/10/20' was drawn and profiled; k=5 is declared\n"
    )


def test_a_base_declaration_is_accepted_by_check(
    frame_grouped: tuple[ProjectStore, pathlib.Path, str],
) -> None:
    """Any ExperimentDeclaration is checked: run as `-m`, `Experiment` is a copy."""
    store, item_store, run_id = frame_grouped
    fields = load(EXAMPLE).model_dump(mode="json") | {"dataset_run_id": run_id}

    result = check(
        ExperimentDeclaration.model_validate(fields),
        store=store,
        item_store_root=item_store,
    )

    assert result.output_shape == (2, 1)


def test_the_run_command_runs_a_study_and_registers_its_candidate(
    frame_grouped: tuple[ProjectStore, pathlib.Path, str],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`python -m page_flip_recognition.experiment run FILE`, with page-flip's options.

    Shrunk to one Trial of one epoch on 16x16 Frames, so it runs on CPU.
    """
    store, item_store, run_id = frame_grouped
    declared = load(EXAMPLE).model_dump(mode="json") | {
        "dataset_run_id": run_id,
        "study": {"n_trials": 1, "objective": "f1", "direction": "maximize"},
        "training": {"max_epochs": 1, "early_stopping_patience": 1},
        "data_pipeline": {
            "stages": [
                {"stage": "image_source"},
                {"stage": "grayscale"},
                {"stage": "resize", "height": 16, "width": 16},
                {"stage": "normalize", "mean": 0.5, "std": 0.5},
            ]
        },
    }
    path = tmp_path / "noise.py"
    path.write_text(
        "from page_flip_recognition.experiment import Experiment\n"
        f"EXPERIMENT = Experiment.model_validate({declared!r})\n"
    )
    project_store = ProjectStore(tmp_path / "run-store")
    shutil.copytree(store.root, project_store.root)

    main(
        [
            "run",
            str(path),
            "--project-store-root",
            str(project_store.root),
            "--item-store-root",
            str(item_store),
        ]
    )

    summary = capsys.readouterr().out.splitlines()[-1]  # after Lightning's progress
    assert summary.startswith(f"{path}: Candidate is Trial 0 (run ")
    assert "95% interval [" in summary
    client = MlflowClient(tracking_uri=project_store.tracking_uri)
    [version] = client.search_model_versions(f"name = '{declared['name']}'")
    assert version.tags["candidate"] == "true"
    trial = client.get_run(version.run_id)
    assert (
        trial.data.tags["mlflow.source.git.commit"]
        == (run_options().source_tags["mlflow.source.git.commit"])
    )
    assert trial.data.params["training_components_hash"] == (TRAINING_COMPONENTS.hash())


def test_a_cross_validated_run_logs_folds_and_registers_a_retrained_candidate(
    frame_grouped: tuple[ProjectStore, pathlib.Path, str],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`run FILE` with `CrossValidation(k=2)`: one Trial, two folds of one epoch.

    Each fold's metrics are on the Trial run; the one registered Candidate is
    a `candidate` run that retrained on every non-Test Frame, with no
    Validation set held out.
    """
    store, item_store, run_id = frame_grouped
    declared = load(EXAMPLE).model_dump(mode="json") | {
        "dataset_run_id": run_id,
        "cross_validation": {"k": 2},
        "study": {"n_trials": 1, "objective": "f1", "direction": "maximize"},
        "training": {"max_epochs": 1, "early_stopping_patience": 1},
        "data_pipeline": {
            "stages": [
                {"stage": "image_source"},
                {"stage": "grayscale"},
                {"stage": "resize", "height": 16, "width": 16},
                {"stage": "normalize", "mean": 0.5, "std": 0.5},
            ]
        },
    }
    path = tmp_path / "noise_cv.py"
    path.write_text(
        "from page_flip_recognition.experiment import Experiment\n"
        f"EXPERIMENT = Experiment.model_validate({declared!r})\n"
    )
    project_store = ProjectStore(tmp_path / "run-store")
    shutil.copytree(store.root, project_store.root)

    main(
        [
            "run",
            str(path),
            "--project-store-root",
            str(project_store.root),
            "--item-store-root",
            str(item_store),
        ]
    )

    summary = capsys.readouterr().out.splitlines()[-1]
    assert summary.startswith(f"{path}: Candidate is Trial 0 (run ")
    client = MlflowClient(tracking_uri=project_store.tracking_uri)
    [version] = client.search_model_versions(f"name = '{declared['name']}'")
    candidate = client.get_run(version.run_id)
    assert candidate.data.tags["run_type"] == "candidate"
    assert candidate.data.params["epochs"] == "1"
    assert "val_f1" not in candidate.data.metrics
    assert "test_f1" in candidate.data.metrics
    study = client.get_run(candidate.data.tags["mlflow.parentRunId"])
    assert study.data.tags["run_type"] == "study"
    [trial] = [
        found
        for found in client.search_runs([candidate.info.experiment_id])
        if found.data.tags["run_type"] == "trial"
    ]
    assert {"fold_0-val_f1", "fold_1-val_f1"} <= set(trial.data.metrics)
    folds = [trial.data.metrics[f"fold_{fold}_best_val_f1"] for fold in (0, 1)]
    assert trial.data.metrics["best_val_f1"] == pytest.approx(sum(folds) / 2)


def test_page_flips_run_options_are_its_own_choices() -> None:
    """Seeded and deterministic, median-pruned, a 95% interval over 1000 Recordings."""
    options = run_options()

    assert options.seed == 0
    assert options.deterministic is True
    assert isinstance(options.sampler, optuna.samplers.TPESampler)
    assert options.sampler_seed == options.bootstrap.seed == 0
    assert isinstance(options.pruner, optuna.pruners.MedianPruner)
    assert (options.bootstrap.resamples, options.bootstrap.confidence) == (1000, 0.95)
    assert len(options.source_tags["mlflow.source.git.commit"]) == 40  # noqa: PLR2004


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (None, "expandable_segments:True"),
        ("max_split_size_mb:64", "max_split_size_mb:64"),
    ],
)
def test_the_command_line_lets_cuda_grow_its_memory_blocks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    before: str | None,
    after: str,
) -> None:
    """Expandable segments unless a person set the allocator up themselves."""
    if before is None:
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    else:
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", before)

    main(["schema"])
    capsys.readouterr()

    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == after
