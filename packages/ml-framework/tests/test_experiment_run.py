"""`run()`: a Study of Trials on a fixture variant, in a temporary Project store."""

import dataclasses
import importlib
import importlib.metadata
import json
import pathlib
import subprocess
import sys
from fractions import Fraction
from typing import Any

import mlflow.artifacts
import mlflow.pyfunc
import numpy as np
import optuna
import pandas as pd
import pytest
import torch
import yaml
from mlflow import MlflowClient
from mlflow.entities import Run
from torch import nn

from ml_framework.architectures import baseline_cnn, load_architectures
from ml_framework.architectures.baseline_cnn import BaselineCNN
from ml_framework.datasets import LazyImageDataset
from ml_framework.experiments import (
    AugmentationStage,
    Bootstrap,
    ChoiceBounds,
    CrossValidation,
    DataPipelineDeclaration,
    ExperimentDeclaration,
    GrayscaleStage,
    ImageSourceStage,
    NoCandidateError,
    NormalizeStage,
    Registration,
    ResizeStage,
    RunOptions,
    StudyResult,
    StudySettings,
    TrainingSettings,
    median_best_epochs,
    run,
    source_tags,
)
from ml_framework.experiments import runner as run_module
from ml_framework.item_store import store_item
from ml_framework.profile import SetName, SplitStrategy, Unit
from ml_framework.project_store import ProjectStore
from ml_framework.splits import SplitError
from ml_framework.testing import write_noise_images
from ml_framework.training.components import (
    TrainingComponents,
    adamw,
    bce_with_logits,
    binary_classification_metrics,
)
from ml_framework.variants import DatasetVariant, FinalizedVariantError, VariantSpec

load_architectures()  # registers baseline_cnn
# The module, which the package's `check` function shadows.
check_module = importlib.import_module("ml_framework.experiments.check")
CLASSES = ("a", "b")
COMPONENTS = TrainingComponents(
    loss=bce_with_logits(), optimizer=adamw(), metrics=binary_classification_metrics()
)
SEVENTY_TEN_TWENTY = SplitStrategy(
    name="70/10/20",
    shares={
        SetName.TRAINING: Fraction(7, 10),
        SetName.VALIDATION: Fraction(1, 10),
        SetName.TEST: Fraction(2, 10),
    },
)
SOURCE_TAGS = {"mlflow.source.git.commit": "f" * 40, "git_dirty": "false"}
# A test's GPU cases: they run where CUDA is (`pytest -m gpu`), else skip.
NEEDS_GPU = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


def _options(**changes: Any) -> RunOptions:  # noqa: ANN401
    return RunOptions(
        **{
            "seed": 0,
            "deterministic": True,
            "batch_size": 16,
            "sampler": optuna.samplers.TPESampler(seed=0),
            "sampler_seed": 0,
            "pruner": optuna.pruners.NopPruner(),
            "bootstrap": Bootstrap(resamples=20, confidence=0.95, seed=0),
            "source_tags": SOURCE_TAGS,
            "accelerator": "cpu",
            "trainer": {
                "enable_progress_bar": False,
                "enable_model_summary": False,
                "log_every_n_steps": 1,
            },
            **changes,
        }
    )


def _finalize(root: pathlib.Path) -> tuple[ProjectStore, pathlib.Path, DatasetVariant]:
    """Finalize a 70/10/20 variant: twenty Groups of three noise images."""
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
    variant = DatasetVariant(
        manifest,
        VariantSpec(name="noise", unit=Unit.ITEM, strategy=SEVENTY_TEN_TWENTY, seed=0),
    )
    variant.finalize(store, item_store)
    return store, item_store, variant


def _declare(run_id: str, **changes: Any) -> ExperimentDeclaration:  # noqa: ANN401
    fields: dict[str, Any] = {
        "project": "demo",
        "name": "noise-baseline",
        "dataset_run_id": run_id,
        "data_pipeline": DataPipelineDeclaration(
            stages=(
                ImageSourceStage(),
                GrayscaleStage(),
                ResizeStage(height=16, width=16),
                NormalizeStage(mean=0.5, std=0.5),
            )
        ),
        "architecture": "baseline_cnn",
        "search_space": {"batch_size": ChoiceBounds(options=(16,))},
        "study": StudySettings(n_trials=2, objective="f1", direction="maximize"),
        "cross_validation": None,
        "training": TrainingSettings(max_epochs=1, early_stopping_patience=1),
    }
    return ExperimentDeclaration(**{**fields, **changes})


def _run(
    stores: tuple[ProjectStore, pathlib.Path, DatasetVariant],
    declaration: ExperimentDeclaration,
    options: RunOptions | None = None,
) -> StudyResult:
    store, item_store, _variant = stores
    return run(
        declaration,
        store=store,
        item_store_root=item_store,
        classes=CLASSES,
        num_outputs=1,
        components=COMPONENTS,
        options=options or _options(),
    )


def _runs(store: ProjectStore, experiment: str) -> list[Run]:
    client = MlflowClient(tracking_uri=store.tracking_uri)
    found = client.get_experiment_by_name(experiment)
    assert found is not None
    return client.search_runs([found.experiment_id])


@pytest.fixture(scope="module")
def study(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[tuple[ProjectStore, pathlib.Path, DatasetVariant], StudyResult]:
    """Two Trials of one epoch on CPU."""
    stores = _finalize(tmp_path_factory.mktemp("run"))
    return stores, _run(stores, _declare(stores[2].run_id or ""))


def test_a_study_is_one_parent_run_with_one_nested_run_per_trial(
    study: tuple[Any, StudyResult],
) -> None:
    """No extra runs: Lightning logs into the Trial runs `run` creates."""
    (store, _, _), result = study
    runs = _runs(store, "noise-baseline")
    by_type: dict[str, list[Run]] = {}
    for found in runs:
        by_type.setdefault(found.data.tags["run_type"], []).append(found)

    assert sorted(by_type) == ["study", "trial"]
    [study_run] = by_type["study"]
    trials = by_type["trial"]
    assert study_run.info.run_id == result.study_run_id
    assert len(trials) == 2  # noqa: PLR2004
    assert {t.data.tags["mlflow.parentRunId"] for t in trials} == {result.study_run_id}
    assert {found.info.status for found in runs} == {"FINISHED"}
    # Each Trial run holds Lightning's training curves.
    assert all("val_f1" in t.data.metrics for t in trials)
    assert all("train_loss" in t.data.metrics for t in trials)


def test_every_run_records_what_produced_it(
    study: tuple[Any, StudyResult],
) -> None:
    """Dataset input, dataset_run_id, declaration, pipeline, shape, git commit."""
    (store, _, variant), result = study
    client = MlflowClient(tracking_uri=store.tracking_uri)
    declaration = _declare(variant.run_id)
    pipeline = declaration.data_pipeline.build()

    for found in _runs(store, "noise-baseline"):
        run_id = found.info.run_id
        [dataset_input] = found.inputs.dataset_inputs
        assert dataset_input.dataset.digest == variant.digest
        assert found.data.tags["dataset_run_id"] == variant.run_id
        assert found.data.tags["mlflow.source.git.commit"] == "f" * 40
        assert found.data.params["input_shape"] == "[1, 16, 16]"
        assert found.data.params["pipeline_hash"] == pipeline.hash
        artifacts = {a.path for a in client.list_artifacts(run_id)}
        assert {
            "declaration.json",
            "data_pipeline.json",
            "training_components.json",
        } <= artifacts
        stored = ExperimentDeclaration.model_validate(
            _artifact_json(store, run_id, "declaration.json")
        )
        assert stored == declaration
        assert _artifact_json(store, run_id, "data_pipeline.json") == (
            pipeline.description()
        )
        if found.data.tags["run_type"] == "trial":
            assert found.data.params["batch_size"] == "16"
            assert "learning_rate" in found.data.params
    assert result.study_run_id


def _artifact_json(store: ProjectStore, run_id: str, path: str) -> Any:  # noqa: ANN401
    local = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path=path, tracking_uri=store.tracking_uri
    )
    return json.loads(pathlib.Path(local).read_text())


def test_each_trial_run_is_found_by_the_variants_digest(
    study: tuple[Any, StudyResult],
) -> None:
    """`datasets.digest` finds the Study and both Trials, and nothing else."""
    (store, _, variant), result = study
    client = MlflowClient(tracking_uri=store.tracking_uri)
    experiment = client.get_experiment_by_name("noise-baseline")
    assert experiment is not None

    found = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"datasets.digest = '{variant.digest}'",
    )

    assert len(found) == 3  # noqa: PLR2004
    assert result.study_run_id in {f.info.run_id for f in found}


def test_the_best_trial_is_registered_as_the_candidate(
    study: tuple[Any, StudyResult],
) -> None:
    """One model version, tagged candidate, scored on the Test set with an interval."""
    (store, _, _), result = study
    client = MlflowClient(tracking_uri=store.tracking_uri)

    [version] = client.search_model_versions("name = 'noise-baseline'")
    assert version.tags["candidate"] == "true"
    assert version.run_id == result.candidate_run_id
    assert str(version.version) == result.model_version
    candidate = client.get_run(result.candidate_run_id)
    assert candidate.data.tags["candidate"] == "true"
    assert {a.path for a in client.list_artifacts(result.candidate_run_id)} >= {
        "candidate"
    }
    assert result.model_uri == f"models:/noise-baseline/{result.model_version}"
    interval = result.test_interval
    assert interval.low <= interval.estimate <= interval.high
    assert interval.estimate == pytest.approx(result.test_metrics["test_f1"])
    study_run = client.get_run(result.study_run_id)
    assert study_run.data.tags["candidate_run_id"] == result.candidate_run_id
    assert study_run.data.metrics["test_f1"] == pytest.approx(interval.estimate)
    assert study_run.data.metrics["test_f1_ci_low"] == pytest.approx(interval.low)
    assert candidate.data.metrics["test_f1_ci_high"] == pytest.approx(interval.high)


def test_only_the_candidates_checkpoints_are_kept_from_completed_trials(
    study: tuple[Any, StudyResult],
) -> None:
    """The losing Trial's checkpoints are deleted; its run record stays."""
    (store, _, _), result = study
    client = MlflowClient(tracking_uri=store.tracking_uri)
    trials = [
        r for r in _runs(store, "noise-baseline") if r.data.tags["run_type"] == "trial"
    ]
    [loser] = [t for t in trials if t.info.run_id != result.candidate_run_id]

    assert result.candidate_checkpoint.is_file()
    assert result.candidate_checkpoint.name == "best.ckpt"
    assert not pathlib.Path(loser.data.tags["checkpoint_dir"]).exists()
    assert client.get_run(loser.info.run_id).data.tags["checkpoints"] == "deleted"
    assert "val_f1" in loser.data.metrics
    assert "learning_rate" in loser.data.params


class _PruneTrialOneAtEpochOne(optuna.pruners.BasePruner):
    """Prune Trial 1 once it reports its second epoch, after a `best` checkpoint."""

    def prune(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> bool:
        """Prune Trial 1 from epoch 1."""
        del study
        return trial.number == 1 and (trial.last_step or 0) >= 1


@pytest.mark.parametrize("keep", [True, False])
def test_a_pruned_trial_keeps_its_checkpoints_only_while_declared(
    tmp_path: pathlib.Path, *, keep: bool
) -> None:
    """Pruned through Optuna's Lightning callback; `lag` is written each epoch."""
    stores = _finalize(tmp_path)
    declaration = _declare(
        stores[2].run_id or "",
        training=TrainingSettings(
            max_epochs=2,
            early_stopping_patience=5,
            lag_every_epochs=1,
            keep_pruned_checkpoints=keep,
        ),
    )

    result = _run(stores, declaration, _options(pruner=_PruneTrialOneAtEpochOne()))

    runs = _runs(stores[0], "noise-baseline")
    [pruned] = [r for r in runs if r.data.tags.get("trial_state") == "PRUNED"]
    assert pruned.info.status == "FINISHED"
    folder = pathlib.Path(pruned.data.tags["checkpoint_dir"])
    assert (folder / "best.ckpt").is_file() is keep
    assert pruned.data.tags["checkpoints"] == ("kept" if keep else "deleted")
    assert result.candidate_trial == 0
    assert (result.candidate_checkpoint.parent / "lag.ckpt").is_file()


class _PruneAll(optuna.pruners.BasePruner):
    def prune(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> bool:
        """Prune every Trial at its first report."""
        del study, trial
        return True


def test_a_study_with_no_completed_trial_has_no_candidate(
    tmp_path: pathlib.Path,
) -> None:
    """The Study run is marked failed, and nothing is registered."""
    stores = _finalize(tmp_path)

    with pytest.raises(NoCandidateError, match="No Trial"):
        _run(stores, _declare(stores[2].run_id or ""), _options(pruner=_PruneAll()))

    [study_run] = [
        r
        for r in _runs(stores[0], "noise-baseline")
        if r.data.tags["run_type"] == "study"
    ]
    assert study_run.info.status == "FAILED"
    client = MlflowClient(tracking_uri=stores[0].tracking_uri)
    assert client.search_model_versions("name = 'noise-baseline'") == []


@pytest.mark.parametrize("enabled", [True, False])
def test_check_runs_first_unless_the_declaration_turns_it_off(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, enabled: bool
) -> None:
    """A failing check stops the Study before any run is made."""
    stores = _finalize(tmp_path)

    def failing_check(*_: object, **__: object) -> None:
        msg = "check ran"
        raise RuntimeError(msg)

    monkeypatch.setattr(run_module, "check", failing_check)
    monkeypatch.setattr(run_module, "_run_study", lambda *_: "studied")
    declaration = _declare(stores[2].run_id or "", check=enabled)

    if enabled:
        with pytest.raises(RuntimeError, match="check ran"):
            _run(stores, declaration)
    else:
        assert _run(stores, declaration) == "studied"


def _set_paths(
    stores: tuple[ProjectStore, pathlib.Path, DatasetVariant], *set_names: SetName
) -> set[pathlib.Path]:
    """Return where the Item Store keeps every Item of these sets."""
    _, item_store, variant = stores
    return {
        path
        for set_name in set_names
        for path in variant.torch_dataset(
            set_name, item_store_root=item_store, pipeline=str, classes=CLASSES
        ).image_paths
    }


ReadLog = list[pathlib.Path | str]


@pytest.fixture(scope="module")
def cross_validated(
    tmp_path_factory: pytest.TempPathFactory, classical_stand_in_for_module: str
) -> tuple[tuple[ProjectStore, pathlib.Path, DatasetVariant], StudyResult, ReadLog]:
    """Two Trials of two folds of one epoch, on CPU, of a classical stand-in.

    Every Item read is logged in order, with markers where the Candidate's
    retraining starts and ends and where its Test set scoring starts.
    """
    stores = _finalize(tmp_path_factory.mktemp("cv"))
    reads: ReadLog = []
    getitem = LazyImageDataset.__getitem__
    retrain = run_module._retrain  # noqa: SLF001
    score = run_module._score_on_test_set  # noqa: SLF001
    checked = run_module.check
    smoke = check_module.smoke_check

    def logged_smoke(declaration: Any, paths: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        reads.extend(paths)  # `check` reads Items by path, not through a Dataset
        return smoke(declaration, paths, **kwargs)

    def logged_check(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        reads.append("check")
        result = checked(*args, **kwargs)
        reads.append("checked")
        return result

    def logged_getitem(self: LazyImageDataset, index: int) -> Any:  # noqa: ANN401
        reads.append(self.image_paths[index])
        return getitem(self, index)

    def logged_retrain(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        reads.append("retrain")
        retrained = retrain(*args, **kwargs)
        reads.append("retrained")
        return retrained

    def logged_score(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        reads.append("score")
        return score(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(LazyImageDataset, "__getitem__", logged_getitem)
        patch.setattr(run_module, "_retrain", logged_retrain)
        patch.setattr(run_module, "_score_on_test_set", logged_score)
        patch.setattr(run_module, "check", logged_check)
        patch.setattr(check_module, "smoke_check", logged_smoke)
        declaration = _declare(
            stores[2].run_id or "",
            architecture=classical_stand_in_for_module,
            cross_validation=CrossValidation(k=2),
            check=True,
        )
        result = _run(stores, declaration)
    return stores, result, reads


def _by_type(store: ProjectStore) -> dict[str, list[Run]]:
    by_type: dict[str, list[Run]] = {}
    for found in _runs(store, "noise-baseline"):
        by_type.setdefault(found.data.tags["run_type"], []).append(found)
    return by_type


def test_cross_validation_logs_each_folds_metrics_on_its_trial_run(
    cross_validated: tuple[Any, StudyResult, ReadLog],
) -> None:
    """Each fold's curves, best score and best epoch; the Trial scores their mean."""
    (store, _, _), _result, _reads = cross_validated
    trials = _by_type(store)["trial"]

    assert len(trials) == 2  # noqa: PLR2004
    for trial in trials:
        metrics = trial.data.metrics
        assert {"fold_0_val_f1", "fold_1_val_f1"} <= set(metrics)
        assert not [name for name in metrics if "-" in name]
        assert {"fold_0_best_epoch", "fold_1_best_epoch"} <= set(metrics)
        folds = [metrics["fold_0_best_val_f1"], metrics["fold_1_best_val_f1"]]
        assert metrics["best_val_f1"] == pytest.approx(np.mean(folds))
        assert trial.data.tags["trial_state"] == "COMPLETE"


def test_the_candidate_is_retrained_on_every_non_test_record_and_registered(
    cross_validated: tuple[Any, StudyResult, ReadLog],
) -> None:
    """One `candidate` run in the Study, trained on Training + Validation, registered.

    Its one epoch is the median of the folds' best epoch counts.
    """
    stores, result, reads = cross_validated
    store, _, variant = stores
    by_type = _by_type(store)
    [study_run] = by_type["study"]
    [candidate] = by_type["candidate"]
    client = MlflowClient(tracking_uri=store.tracking_uri)

    assert candidate.info.run_id == result.candidate_run_id
    assert candidate.data.tags["mlflow.parentRunId"] == result.study_run_id
    assert candidate.data.tags["trial_number"] == str(result.candidate_trial)
    assert candidate.data.params["epochs"] == "1"
    assert candidate.data.params["fold_best_epochs"] == "[0, 0]"
    assert candidate.data.tags["dataset_run_id"] == variant.run_id
    assert candidate.info.status == "FINISHED"
    assert study_run.data.tags["candidate_run_id"] == result.candidate_run_id
    [version] = client.search_model_versions("name = 'noise-baseline'")
    assert version.run_id == result.candidate_run_id
    assert result.candidate_checkpoint.name == "candidate.ckpt"
    assert result.candidate_checkpoint.is_file()
    [best] = [
        t
        for t in by_type["trial"]
        if t.data.tags["trial_number"] == str(result.candidate_trial)
    ]
    assert best.data.tags["retrained_as"] == result.candidate_run_id
    assert candidate.data.params["retrain_epochs_rule"] == "median_best_epochs"
    retraining = reads[reads.index("retrain") + 1 : reads.index("retrained")]
    assert set(retraining) == _set_paths(stores, SetName.TRAINING, SetName.VALIDATION)
    assert len(retraining) == len(set(retraining))  # one epoch


def test_the_test_set_is_read_only_to_score_the_candidate(
    cross_validated: tuple[Any, StudyResult, ReadLog],
) -> None:
    """No fold, Trial or retraining reads a Test set Item."""
    stores, result, reads = cross_validated
    test = _set_paths(stores, SetName.TEST)

    before = reads[: reads.index("score")]
    after = reads[reads.index("score") :]
    assert not test & set(before)
    assert test <= set(after)
    assert "test_f1" in result.test_metrics


def test_check_reads_no_test_set_item_under_cross_validation(
    cross_validated: tuple[Any, StudyResult, ReadLog],
) -> None:
    """`check` runs first and passes Training set Items forward, never Test set ones."""
    stores, _result, reads = cross_validated
    checking = reads[reads.index("check") + 1 : reads.index("checked")]

    assert reads.index("check") == 0
    assert checking
    assert set(checking) <= _set_paths(stores, SetName.TRAINING)
    assert not set(checking) & _set_paths(stores, SetName.TEST)


def test_the_best_trials_fold_checkpoints_go_once_the_candidate_is_retrained(
    cross_validated: tuple[Any, StudyResult, ReadLog],
) -> None:
    """The retrained Candidate's checkpoint is kept; the best Trial's folds are not."""
    (store, _, _), result, _reads = cross_validated
    [best] = [
        t
        for t in _by_type(store)["trial"]
        if t.data.tags["trial_number"] == str(result.candidate_trial)
    ]

    assert not pathlib.Path(best.data.tags["checkpoint_dir"]).exists()
    assert best.data.tags["checkpoints"] == "deleted"
    assert result.candidate_checkpoint.is_file()


def test_the_project_chooses_the_fold_seed_and_how_long_the_candidate_retrains(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, classical_stand_in: str
) -> None:
    """The declared fold seed, and RunOptions. retrain rule and Registration."""
    stores = _finalize(tmp_path)
    drawn = DatasetVariant.folds
    seeds: list[int | None] = []

    def recorded(self: DatasetVariant, k: int, *, seed: int | None = None) -> Any:  # noqa: ANN401
        seeds.append(seed)
        return drawn(self, k, seed=seed)

    def two_epochs(fold_best_epochs: Any) -> int:  # noqa: ANN401
        del fold_best_epochs
        return 2

    monkeypatch.setattr(DatasetVariant, "folds", recorded)
    declaration = _declare(
        stores[2].run_id or "",
        architecture=classical_stand_in,
        cross_validation=CrossValidation(k=2, seed=7),
        study=StudySettings(n_trials=1, objective="f1", direction="maximize"),
        check=False,
    )

    registration = Registration(requirements=("onnxruntime",), input_example=True)

    result = _run(
        stores,
        declaration,
        _options(retrain_epochs=two_epochs, registration=registration),
    )

    assert seeds == [7]  # drawn once per run, with the declared seed
    [candidate] = _by_type(stores[0])["candidate"]
    assert candidate.data.params["epochs"] == "2"
    assert candidate.data.params["retrain_epochs_rule"] == "two_epochs"
    assert candidate.data.metrics["epoch"] == 1  # Lightning counts from 0
    # The Retrained Candidate is registered as the Project's Registration says.
    folder = _registered_candidate(((stores[0],), result), tmp_path / "model")
    assert (folder / "requirements.txt").read_text().split() == [
        f"mlflow=={importlib.metadata.version('mlflow')}",
        f"onnxruntime=={importlib.metadata.version('onnxruntime')}",
    ]
    assert (folder / "input_example.json").is_file()


@pytest.mark.parametrize("k", [3, 5])
def test_a_trial_scores_the_mean_of_its_k_folds(
    tmp_path: pathlib.Path, k: int, classical_stand_in: str
) -> None:
    """Each of k folds is logged; the Trial and the Study score by their mean."""
    stores = _finalize(tmp_path)
    declaration = _declare(
        stores[2].run_id or "",
        architecture=classical_stand_in,
        cross_validation=CrossValidation(k=k),
        study=StudySettings(n_trials=1, objective="f1", direction="maximize"),
        check=False,
    )

    result = _run(stores, declaration)

    [trial] = _by_type(stores[0])["trial"]
    folds = [trial.data.metrics[f"fold_{fold}_best_val_f1"] for fold in range(k)]
    assert f"fold_{k}_best_val_f1" not in trial.data.metrics
    assert trial.data.metrics["best_val_f1"] == pytest.approx(np.mean(folds))
    study = optuna.load_study(
        study_name=f"noise-baseline/{result.study_run_id}",
        storage=stores[0].optuna_storage,
    )
    assert study.best_value == pytest.approx(np.mean(folds))
    assert len(_by_type(stores[0])["candidate"]) == 1


def test_every_fold_and_the_retrained_candidate_start_from_the_same_weights(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, classical_stand_in: str
) -> None:
    """Fresh weights from the Trial's seed each time: nothing carries between folds."""
    stores = _finalize(tmp_path)
    network = run_module._network  # noqa: SLF001
    initial: list[dict[str, torch.Tensor]] = []

    def recorded(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        model = network(*args, **kwargs)
        initial.append({k: v.clone() for k, v in model.state_dict().items()})
        return model

    monkeypatch.setattr(run_module, "_network", recorded)
    declaration = _declare(
        stores[2].run_id or "",
        architecture=classical_stand_in,
        cross_validation=CrossValidation(k=2),
        study=StudySettings(n_trials=1, objective="f1", direction="maximize"),
        check=False,
    )

    _run(stores, declaration)

    assert len(initial) == 3  # two folds, then the Candidate  # noqa: PLR2004
    for weights in initial[1:]:
        assert weights.keys() == initial[0].keys()
        assert all(torch.equal(weights[k], initial[0][k]) for k in weights)


def test_a_cross_validated_trial_can_be_pruned_between_folds(
    tmp_path: pathlib.Path, classical_stand_in: str
) -> None:
    """Pruned on the mean of its first fold, it never trains the second."""
    stores = _finalize(tmp_path)
    declaration = _declare(
        stores[2].run_id or "",
        architecture=classical_stand_in,
        cross_validation=CrossValidation(k=2),
        study=StudySettings(n_trials=1, objective="f1", direction="maximize"),
        check=False,
    )

    with pytest.raises(NoCandidateError):
        _run(stores, declaration, _options(pruner=_PruneAll()))

    [trial] = _by_type(stores[0])["trial"]
    assert trial.data.tags["trial_state"] == "PRUNED"
    assert "fold_0_best_val_f1" in trial.data.metrics
    assert "fold_1_best_val_f1" not in trial.data.metrics
    assert "fold_1_val_f1" not in trial.data.metrics


def test_more_folds_than_non_test_groups_are_refused_before_any_run(
    tmp_path: pathlib.Path, classical_stand_in: str
) -> None:
    """Sixteen non-Test Groups can't make seventeen folds."""
    stores = _finalize(tmp_path)
    declaration = _declare(
        stores[2].run_id or "",
        architecture=classical_stand_in,
        cross_validation=CrossValidation(k=17),
        check=False,
    )

    with pytest.raises(SplitError, match="17 folds"):
        _run(stores, declaration)

    client = MlflowClient(tracking_uri=stores[0].tracking_uri)
    assert client.get_experiment_by_name("noise-baseline") is None


@pytest.mark.parametrize(
    ("fold_best_epochs", "epochs"),
    [([0], 1), ([0, 2, 5], 3), ([0, 1], 2), ([3, 3, 9, 9], 7)],
)
def test_the_candidate_retrains_for_the_median_best_epoch_count_rounded_up(
    fold_best_epochs: list[int], epochs: int
) -> None:
    """Best epochs count from 0, so a fold best at epoch 0 trained 1 epoch."""
    assert median_best_epochs(fold_best_epochs) == epochs


def test_a_draft_variant_is_not_logged_as_an_input() -> None:
    """Only a finalized variant has a stored Manifest to point at."""
    draft = DatasetVariant(
        pd.DataFrame(
            {
                "file_hash": [f"{i:064x}" for i in range(20)],
                "label": ["a", "b"] * 10,
                "group": [f"g{i}" for i in range(20)],
                "wave": ["early"] * 20,
            }
        ),
        VariantSpec(name="draft", unit=Unit.ITEM, strategy=SEVENTY_TEN_TWENTY, seed=0),
    )

    with pytest.raises(FinalizedVariantError, match="finalized"):
        draft.dataset_input("experiment")


def test_source_tags_name_the_commit_and_whether_the_tree_changed(
    tmp_path: pathlib.Path,
) -> None:
    """A git checkout gives its HEAD; any other folder warns and says unknown."""
    with pytest.warns(UserWarning, match="No git commit"):
        assert source_tags(tmp_path) == {
            "mlflow.source.git.commit": "unknown",
            "git_dirty": "unknown",
        }

    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-q")
    (tmp_path / "file").write_text("one")
    git("add", "file")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "one")

    assert source_tags(tmp_path) == {
        "mlflow.source.git.commit": git("rev-parse", "HEAD"),
        "git_dirty": "false",
    }
    (tmp_path / "file").write_text("two")
    assert source_tags(tmp_path)["git_dirty"] == "true"


def test_a_second_study_of_the_experiment_adds_a_candidate_version(
    tmp_path: pathlib.Path,
) -> None:
    """The registered model is the Experiment's; each Study adds one version."""
    stores = _finalize(tmp_path)
    declaration = _declare(
        stores[2].run_id or "",
        study=StudySettings(n_trials=1, objective="f1", direction="maximize"),
    )

    first = _run(stores, declaration)
    second = _run(stores, declaration)

    assert (first.model_version, second.model_version) == ("1", "2")
    assert first.study_run_id != second.study_run_id


def test_a_variant_with_an_empty_set_is_refused_before_any_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty Validation set could score no Trial; nothing is logged."""
    stores = _finalize(tmp_path)
    serve = DatasetVariant.torch_dataset

    def no_validation_set(
        variant: DatasetVariant,
        set_name: SetName,
        **kwargs: Any,  # noqa: ANN401
    ) -> object:
        dataset = serve(variant, set_name, **kwargs)
        if set_name is SetName.VALIDATION:
            dataset.image_paths, dataset.labels = [], []
        return dataset

    monkeypatch.setattr(DatasetVariant, "torch_dataset", no_validation_set)

    with pytest.raises(ValueError, match=r"empty sets: \['validation'\]"):
        _run(stores, _declare(stores[2].run_id or "", check=False))

    client = MlflowClient(tracking_uri=stores[0].tracking_uri)
    assert client.get_experiment_by_name("noise-baseline") is None


def _registered_candidate(
    study: tuple[Any, StudyResult], tmp_path: pathlib.Path
) -> pathlib.Path:
    """Download the registered Candidate's folder and return it."""
    store = study[0][0]
    client = MlflowClient(tracking_uri=store.tracking_uri)
    [version] = client.search_model_versions("name = 'noise-baseline'")
    return pathlib.Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=version.source, dst_path=str(tmp_path)
        )
    )


def test_the_registered_candidate_is_onnx_with_no_pickle_in_it(
    study: tuple[Any, StudyResult], tmp_path: pathlib.Path
) -> None:
    """An ONNX flavor only: no file that torch.save or pickle wrote."""
    folder = _registered_candidate(study, tmp_path)
    files = sorted(p.name for p in folder.rglob("*") if p.is_file())

    assert "model.onnx" in files
    assert not [f for f in files if f.endswith((".ckpt", ".pt", ".pth", ".pkl"))]
    mlmodel = yaml.safe_load((folder / "MLmodel").read_text())
    assert set(mlmodel["flavors"]) == {"onnx", "python_function"}
    assert mlmodel["flavors"]["onnx"]["providers"] == ["CPUExecutionProvider"]
    [features] = json.loads(mlmodel["signature"]["inputs"])
    assert features["tensor-spec"]["shape"] == [-1, 1, 16, 16]  # any batch size


def test_the_registered_candidates_environment_lists_only_what_loading_needs(
    study: tuple[Any, StudyResult], tmp_path: pathlib.Path
) -> None:
    """MLflow, onnxruntime and numpy, pinned: nothing editable or local."""
    folder = _registered_candidate(study, tmp_path)
    expected = [
        f"mlflow=={importlib.metadata.version('mlflow')}",
        f"onnxruntime=={importlib.metadata.version('onnxruntime')}",
        f"numpy=={importlib.metadata.version('numpy')}",
    ]

    requirements = (folder / "requirements.txt").read_text().split()
    assert requirements == expected
    conda = yaml.safe_load((folder / "conda.yaml").read_text())
    [pip] = [d for d in conda["dependencies"] if isinstance(d, dict)]
    assert pip["pip"] == expected
    python_env = yaml.safe_load((folder / "python_env.yaml").read_text())
    assert python_env["dependencies"] == ["-r requirements.txt"]


def test_the_registered_candidate_holds_no_input_example(
    study: tuple[Any, StudyResult], tmp_path: pathlib.Path
) -> None:
    """Its signature describes the input; beyond model.onnx it is under 1 MiB."""
    folder = _registered_candidate(study, tmp_path)
    files = {p.name: p.stat().st_size for p in folder.rglob("*") if p.is_file()}

    assert not [name for name in files if "example" in name]
    assert sum(files.values()) - files["model.onnx"] < 2**20
    mlmodel = yaml.safe_load((folder / "MLmodel").read_text())
    assert "saved_input_example_info" not in mlmodel
    [features] = json.loads(mlmodel["signature"]["inputs"])
    [outputs] = json.loads(mlmodel["signature"]["outputs"])
    assert features["tensor-spec"] == {"dtype": "float32", "shape": [-1, 1, 16, 16]}
    assert outputs["tensor-spec"] == {"dtype": "float32", "shape": [-1, 1]}


def _test_batch(
    stores: tuple[ProjectStore, pathlib.Path, DatasetVariant], size: int
) -> torch.Tensor:
    _store, item_store, variant = stores
    built = _declare(variant.run_id or "").data_pipeline.build().build()
    test_set = variant.torch_dataset(
        SetName.TEST,
        item_store_root=item_store,
        pipeline=built.evaluation,
        classes=CLASSES,
    )
    return torch.stack([test_set[i % len(test_set)][0] for i in range(size)])


def _candidate_predicts(result: StudyResult, batch: torch.Tensor) -> np.ndarray:
    """Return what the Candidate's Lightning checkpoint predicts for `batch`."""
    candidate = BaselineCNN.load_from_checkpoint(
        result.candidate_checkpoint, map_location="cpu"
    ).eval()
    with torch.no_grad():
        return candidate(batch).numpy()


# Predicts with a registered Candidate's folder in a fresh interpreter, through
# onnxruntime alone or through mlflow.pyfunc. Importing the ML Framework,
# torch, Lightning or onnx fails (and mlflow too, for onnxruntime), and numpy
# reads and writes with pickling off.
_ISOLATED = """
import pathlib, sys
how, model, folder = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
blocked = ["ml_framework", "torch", "lightning", "onnx", "optuna"]
if how == "onnxruntime":
    blocked.append("mlflow")
for name in blocked:
    sys.modules[name] = None
import numpy as np
batch = np.load(folder / "batch.npy", allow_pickle=False)
if how == "onnxruntime":
    import onnxruntime
    session = onnxruntime.InferenceSession(str(model / "model.onnx"))
    [outputs] = session.run(None, {"features": batch})
else:
    import mlflow.pyfunc
    outputs = mlflow.pyfunc.load_model(str(model)).predict(batch)["outputs"]
np.save(folder / "outputs.npy", outputs, allow_pickle=False)
"""


def _predict_in_isolation(
    how: str, model: pathlib.Path, batch: torch.Tensor, folder: pathlib.Path
) -> np.ndarray:
    """Run `_ISOLATED` on `batch`, `how` being "onnxruntime" or "pyfunc"."""
    np.save(folder / "batch.npy", batch.numpy())
    subprocess.run(  # noqa: S603 - this interpreter, a fixed script
        [sys.executable, "-I", "-c", _ISOLATED, how, str(model), str(folder)],
        check=True,
    )
    return np.load(folder / "outputs.npy")


def test_the_registered_candidate_loads_through_pyfunc_without_the_training_stack(
    study: tuple[Any, StudyResult], tmp_path: pathlib.Path
) -> None:
    """mlflow.pyfunc loads it from its folder in a process with no torch."""
    stores, result = study
    folder = _registered_candidate(study, tmp_path / "model")
    batch = _test_batch(stores, 2)

    outputs = _predict_in_isolation("pyfunc", folder, batch, tmp_path)

    expected = _candidate_predicts(result, batch)
    np.testing.assert_allclose(outputs, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("size", [1, 4])
def test_the_registered_candidate_predicts_as_the_candidate_does(
    study: tuple[Any, StudyResult],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    size: int,
) -> None:
    """Through mlflow.pyfunc, and onnxruntime with no ML Framework, at any size."""
    stores, result = study
    store = stores[0]
    batch = _test_batch(stores, size)
    expected = _candidate_predicts(result, batch)

    monkeypatch.setenv("MLFLOW_TRACKING_URI", store.tracking_uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", store.tracking_uri)
    predicted = mlflow.pyfunc.load_model(result.model_uri).predict(batch.numpy())
    from_pyfunc = predicted["outputs"]  # by the ONNX graph's output name
    folder = mlflow.artifacts.download_artifacts(
        artifact_uri=result.model_uri, dst_path=str(tmp_path / "model")
    )
    from_onnxruntime = _predict_in_isolation(
        "onnxruntime", pathlib.Path(folder), batch, tmp_path
    )

    assert from_onnxruntime.shape == (size, 1)
    np.testing.assert_allclose(from_pyfunc, expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(from_onnxruntime, expected, rtol=1e-4, atol=1e-5)


def test_registration_pins_the_distribution_installed_for_each_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where onnxruntime-gpu provides onnxruntime, it is what's listed."""
    installed = {"onnxruntime-gpu": "1.32.0", "numpy": "2.5.4"}
    monkeypatch.setattr(
        importlib.metadata,
        "packages_distributions",
        lambda: {"onnxruntime": ["onnxruntime-gpu"], "numpy": ["numpy"]},
    )
    monkeypatch.setattr(importlib.metadata, "version", installed.__getitem__)

    assert Registration().pinned_requirements() == [
        "onnxruntime-gpu==1.32.0",
        "numpy==2.5.4",
    ]


def test_registration_refuses_a_module_no_installed_distribution_provides() -> None:
    """Refused when RunOptions are built, not after the Study has trained."""
    with pytest.raises(ValueError, match="'no_such_module' needs one installed"):
        Registration(requirements=("no_such_module",))


def test_a_project_chooses_what_the_registered_candidate_carries(
    tmp_path: pathlib.Path,
) -> None:
    """Its own requirements, an input example, and its execution providers."""
    stores = _finalize(tmp_path)
    registration = Registration(
        requirements=("onnxruntime",),
        input_example=True,
        execution_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    result = _run(
        stores, _declare(stores[2].run_id or ""), _options(registration=registration)
    )
    folder = _registered_candidate(((stores[0],), result), tmp_path / "model")

    assert (folder / "requirements.txt").read_text().split() == [
        f"mlflow=={importlib.metadata.version('mlflow')}",
        f"onnxruntime=={importlib.metadata.version('onnxruntime')}",
    ]
    assert (folder / "input_example.json").is_file()
    mlmodel = yaml.safe_load((folder / "MLmodel").read_text())
    assert mlmodel["flavors"]["onnx"]["providers"] == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_the_projects_seed_is_logged_on_every_run(tmp_path: pathlib.Path) -> None:
    """The Study run and each Trial run record it; a Trial also its own seed."""
    stores = _finalize(tmp_path)
    _run(stores, _declare(stores[2].run_id or ""), _options(seed=1234))

    runs = _runs(stores[0], "noise-baseline")
    assert {r.data.params["seed"] for r in runs} == {"1234"}
    trials = [r for r in runs if r.data.tags["run_type"] == "trial"]
    assert sorted(
        (int(r.data.tags["trial_number"]), r.data.params["trial_seed"]) for r in trials
    ) == [(0, "1234"), (1, "1235")]


class _PruneTrialOneAtFirstReport(optuna.pruners.BasePruner):
    def prune(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> bool:
        """Prune Trial 1 at its first validation, before any checkpoint."""
        del study
        return trial.number == 1


def test_a_trial_pruned_before_any_checkpoint_is_tagged_as_having_none(
    tmp_path: pathlib.Path,
) -> None:
    """Kept, but nothing was saved: the tag says what is on disk."""
    stores = _finalize(tmp_path)
    _run(
        stores,
        _declare(stores[2].run_id or ""),
        _options(pruner=_PruneTrialOneAtFirstReport()),
    )

    [pruned] = [
        r
        for r in _runs(stores[0], "noise-baseline")
        if r.data.tags.get("trial_state") == "PRUNED"
    ]
    folder = pathlib.Path(pruned.data.tags["checkpoint_dir"])
    assert pruned.data.tags["checkpoints"] == "none"
    assert not list(folder.glob("*.ckpt"))


def test_lag_is_written_every_lag_every_epochs_epochs(tmp_path: pathlib.Path) -> None:
    """Every second epoch of three: written after epoch 1, not again after 2."""
    stores = _finalize(tmp_path)
    declaration = _declare(
        stores[2].run_id or "",
        study=StudySettings(n_trials=1, objective="f1", direction="maximize"),
        training=TrainingSettings(
            max_epochs=3, early_stopping_patience=5, lag_every_epochs=2
        ),
    )

    result = _run(stores, declaration)

    lag = torch.load(
        result.candidate_checkpoint.parent / "lag.ckpt",
        map_location="cpu",
        weights_only=False,
    )
    assert lag["epoch"] == 1


@pytest.mark.parametrize(
    "choice",
    [
        "seed",
        "deterministic",
        "batch_size",
        "sampler",
        "sampler_seed",
        "pruner",
        "bootstrap",
        "source_tags",
    ],
)
def test_every_policy_choice_is_the_projects_to_make(choice: str) -> None:
    """RunOptions has no default for any of them (ADR 0005)."""
    fields = {
        "seed": 0,
        "deterministic": True,
        "batch_size": 16,
        "sampler": optuna.samplers.RandomSampler(),
        "sampler_seed": None,
        "pruner": optuna.pruners.NopPruner(),
        "bootstrap": Bootstrap(resamples=10, confidence=0.9, seed=0),
        "source_tags": {},
    }
    del fields[choice]

    with pytest.raises(TypeError, match=choice):
        RunOptions(**fields)


def _augmenting(run_id: str) -> ExperimentDeclaration:
    """`_declare`, with random Augmentations in its Data Pipeline."""
    return _declare(
        run_id,
        data_pipeline=DataPipelineDeclaration(
            stages=(
                ImageSourceStage(),
                GrayscaleStage(),
                ResizeStage(height=16, width=16),
                AugmentationStage(transform="Rotate", params={"limit": 90, "p": 0.5}),
                AugmentationStage(transform="HorizontalFlip", params={"p": 0.5}),
                NormalizeStage(mean=0.5, std=0.5),
            )
        ),
        training=TrainingSettings(max_epochs=2, early_stopping_patience=2),
    )


def _weights(result: StudyResult) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(
        result.candidate_checkpoint, map_location="cpu", weights_only=False
    )
    return checkpoint["state_dict"]


def _losses(store: ProjectStore, result: StudyResult) -> list[list[float]]:
    """Each Trial's Training and Validation set loss per epoch, in Trial order."""
    client = MlflowClient(tracking_uri=store.tracking_uri)
    trials = sorted(
        (
            found
            for found in _runs(store, "noise-baseline")
            if found.data.tags.get("mlflow.parentRunId") == result.study_run_id
        ),
        key=lambda found: int(found.data.tags["trial_number"]),
    )
    return [
        [
            metric.value
            for name in ("train_loss", "val_loss")
            for metric in client.get_metric_history(found.info.run_id, name)
        ]
        for found in trials
    ]


@pytest.mark.parametrize("accelerator", ["cpu", pytest.param("gpu", marks=NEEDS_GPU)])
def test_one_seed_trains_the_same_candidate_bit_for_bit(
    tmp_path: pathlib.Path, accelerator: str
) -> None:
    """Two Studies from one RunOptions give equal losses, weights and scores.

    On CPU this catches randomness the seed doesn't reach: Augmentations,
    loader workers, shuffling, the sampler. CUDA kernels that aren't
    deterministic only show on a GPU, in the `gpu` case.
    """
    stores = _finalize(tmp_path)
    declaration = _augmenting(stores[2].run_id or "")
    options = _options(accelerator=accelerator, num_workers=2)

    first, second = (_run(stores, declaration, options) for _ in range(2))

    losses = _losses(stores[0], first)
    assert all(losses)
    assert losses == _losses(stores[0], second)
    a, b = _weights(first), _weights(second)
    assert [key for key in a if not torch.equal(a[key], b[key])] == []
    assert first.test_metrics == second.test_metrics
    assert first.test_interval == second.test_interval


def test_every_run_records_its_seed_and_that_it_reproduces(
    study: tuple[Any, StudyResult],
) -> None:
    """Each run logs the seed and determinism asked for, and is tagged reproducible.

    The Study run also logs how it searched and scored: sampler, pruner, bootstrap.
    """
    (store, _, _), _result = study
    runs = _runs(store, "noise-baseline")

    for found in runs:
        assert found.data.params["seed"] == "0"
        assert found.data.params["deterministic"] == "true"
        assert found.data.tags["reproducible"] == "true"
        assert found.data.tags["nondeterministic_ops"] == "none"
        assert found.data.tags["device"] == "cpu"
        assert found.data.tags["torch_version"] == torch.__version__
    [study_run] = [found for found in runs if found.data.tags["run_type"] == "study"]
    assert {
        key: study_run.data.params[key]
        for key in (
            "sampler",
            "sampler_seed",
            "pruner",
            "bootstrap_resamples",
            "bootstrap_confidence",
            "bootstrap_seed",
        )
    } == {
        "sampler": "TPESampler",
        "sampler_seed": "0",
        "pruner": "NopPruner",
        "bootstrap_resamples": "20",
        "bootstrap_confidence": "0.95",
        "bootstrap_seed": "0",
    }
    assert "sampler" not in {
        key for found in runs if found is not study_run for key in found.data.params
    }


@pytest.mark.parametrize(
    ("accelerator", "deterministic", "benchmark", "ops"),
    [
        ("cpu", False, False, "unchecked"),
        ("cpu", True, True, "none"),
        pytest.param(
            "gpu", "warn", False, "adaptive_avg_pool2d_backward_cuda", marks=NEEDS_GPU
        ),
    ],
)
def test_a_run_that_may_not_reproduce_is_tagged_so(  # noqa: PLR0913 - parametrized
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    accelerator: str,
    deterministic: bool | str,
    benchmark: bool,
    ops: str,
) -> None:
    """Not deterministic, letting cuDNN benchmark, or "warn" with an op that has none.

    Under "warn", PyTorch's own adaptive pool, which has no deterministic CUDA
    backward, is named on the Trial and the Study.
    """
    monkeypatch.setattr(baseline_cnn, "AdaptiveAvgPool2d", nn.AdaptiveAvgPool2d)
    # The Trainer sets cuDNN's benchmark for the whole process; restore it after.
    monkeypatch.setattr(
        torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark
    )
    stores = _finalize(tmp_path)
    options = _options(accelerator=accelerator, deterministic=deterministic)
    options = dataclasses.replace(
        options, trainer={**options.trainer, "benchmark": benchmark}
    )

    _run(stores, _declare(stores[2].run_id or ""), options)

    runs = _runs(stores[0], "noise-baseline")
    assert {found.data.tags["reproducible"] for found in runs} == {"false"}
    assert {found.data.tags["nondeterministic_ops"] for found in runs} == {ops}
    assert {found.data.tags["cudnn_benchmark"] for found in runs} == {
        str(benchmark).lower()
    }


def test_determinism_is_chosen_only_through_its_own_field() -> None:
    """Passing it among the Trainer's arguments too would hide which one wins."""
    with pytest.raises(ValueError, match="its own RunOptions field"):
        _options(trainer={"deterministic": False})
