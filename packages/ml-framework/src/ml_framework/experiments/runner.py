"""`run()`: an Experiment's Study, its Trials, and the Candidate it produces.

One Project store holds the runs (ADR 0003). The Experiment is an MLflow
experiment of the same name; its Study is a parent run and each Trial a
nested child run that `run` creates itself and hands to Lightning's
`MLFlowLogger`, so each Trial is exactly one run. Optuna keeps the Study in
the store's `optuna.db`, and prunes Trials through its Lightning callback.

Every Study and Trial run records what produced it: the finalized Dataset
Variant as a dataset input (its Manifest hash as the digest) and a
`dataset_run_id` tag, the declaration, the Data Pipeline's description and
hash, the Training Components, the input shape, and the source version the
Project passes. A Trial also records its point of the Search Space.

A declaration refuses `CrossValidation(k)` for a neural-network Architecture,
which every Architecture today is (ADR 0007); the k-fold loop below stays for a
classical model. With `CrossValidation(k)` declared, each Trial instead trains
k times, once per fold of the pooled Training and Validation sets
(`DatasetVariant.folds`, drawn once per run with the declared seed, or the
variant's), each fold from fresh weights and the Trial's one seed. Each fold's
curves are logged on the Trial run prefixed `fold_<i>_`, such as
`fold_0_val_f1`, with its best score as `fold_<i>_best_val_<objective>` and its
best epoch as `fold_<i>_best_epoch`. The Trial's score is the mean of its
folds' best scores. The pruner then sees one step per fold, not per epoch: the
running mean is reported after each fold, at step 0 to k-1, so a Trial can be
pruned between folds but not within one, and a pruner's step settings (such as
`n_warmup_steps`) count folds. The Candidate is then the best Trial's
hyperparameters retrained once, in a `candidate` run nested in the Study run,
on every non-Test Record for as many epochs as `RunOptions.retrain_epochs`
gives from the folds' best epochs, with no Validation set; the best Trial's
fold checkpoints are then deleted.

When the Study ends, its best Trial is the Candidate (or, with
cross-validation, is retrained as it). The Candidate is scored once on the
Test set, and only then: nothing before reads the Test set. Its score has a
confidence interval that resamples whole Groups; it is logged as an MLflow
ONNX model and registered in the Model Registry. Checkpoints of
the completed Trials that lost are deleted; pruned Trials' stay while the
declaration keeps them. Every Trial's run record stays.

How the Study runs (seed, determinism, sampler, pruner, bootstrap, source
tags, accelerator, workers, extra Trainer settings, and how long a
cross-validated Candidate retrains) is the Project's choice,
passed as `RunOptions`; the Framework sets none of the policy. Every run logs
its seed and whether it trained deterministically, and is tagged
`reproducible`: `true` only if training again from its seed, with the same
software on the same device (its `torch_version`, `cuda_version`,
`cudnn_version` and `device` tags), gives the same weights bit for bit.
"""

import contextlib
import copy
import dataclasses
import importlib.metadata
import json
import math
import pathlib
import shutil
import statistics
import subprocess
import tempfile
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Literal

import lightning as L
import mlflow.onnx
import numpy as np
import optuna
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.utils.mlflow_tags import MLFLOW_PARENT_RUN_ID
from optuna.trial import TrialState
from optuna_integration import PyTorchLightningPruningCallback
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from ml_framework.experiments.bootstrap import ConfidenceInterval, group_bootstrap
from ml_framework.experiments.check import check
from ml_framework.experiments.declaration import ExperimentDeclaration
from ml_framework.manifest import effective_groups
from ml_framework.pipelines import BuiltPipeline, DataPipeline, StageKind
from ml_framework.profile import SetName
from ml_framework.project_store import ProjectStore
from ml_framework.tracking import terminating
from ml_framework.training.components import TrainingComponents
from ml_framework.variants import (
    RUN_TYPE_TAG,
    DatasetVariant,
    VariantStoreError,
    load_variant,
)

STUDY_RUN = "study"
TRIAL_RUN = "trial"
# The run of a Candidate retrained on all non-Test Records after cross-validation.
CANDIDATE_RUN = "candidate"
# How a Study or Trial run used its Dataset Variant, as the input's context.
INPUT_CONTEXT = "experiment"
DECLARATION_ARTIFACT = "declaration.json"
PIPELINE_ARTIFACT = "data_pipeline.json"
COMPONENTS_ARTIFACT = "training_components.json"
# Where the Candidate is logged on its Trial run, as an MLflow ONNX model.
CANDIDATE_MODEL = "candidate"
# The ONNX graph's input and output names, and its one dynamic axis.
ONNX_INPUT, ONNX_OUTPUT, BATCH_AXIS = "features", "outputs", "batch"
CANDIDATE_TAG = "candidate"
BEST_CHECKPOINT = "best"
LAG_CHECKPOINT = "lag"
# The retrained Candidate's checkpoint, saved when its fixed epochs end.
CANDIDATE_CHECKPOINT = "candidate"
GIT_COMMIT_TAG = "mlflow.source.git.commit"
GIT_DIRTY_TAG = "git_dirty"
UNKNOWN = "unknown"
# How PyTorch words the warning `use_deterministic_algorithms(True,
# warn_only=True)` gives for an op with no deterministic implementation.
NONDETERMINISTIC = " does not have a deterministic implementation"
# The Trial user attribute listing the ops that warned so.
OPS_ATTR = "nondeterministic_ops"
# The Trial user attribute listing each fold's best epoch, counted from 0.
FOLD_EPOCHS_ATTR = "fold_best_epochs"
# On the best Trial's run: the run its hyperparameters were retrained in.
RETRAINED_AS_TAG = "retrained_as"
# On the retrained Candidate's run: how many epochs it trained, and by which rule.
EPOCHS_PARAM = "epochs"
EPOCHS_RULE_PARAM = "retrain_epochs_rule"


class NoCandidateError(RuntimeError):
    """No Trial of the Study completed, so the Experiment has no Candidate."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class Bootstrap:
    """How the Candidate's Test set interval is drawn (`group_bootstrap`)."""

    resamples: int
    confidence: float
    seed: int


def median_best_epochs(fold_best_epochs: Sequence[int]) -> int:
    """Return the median of the epochs each fold trained to reach its best, rounded up.

    A fold's count is its best epoch, counted from 0, plus 1. This is the
    default of `RunOptions.retrain_epochs`.
    """
    return math.ceil(statistics.median(epoch + 1 for epoch in fold_best_epochs))


@dataclasses.dataclass(frozen=True, kw_only=True)
class Registration:
    """What the registered Candidate's MLflow model carries.

    `requirements` are the modules loading it needs beyond MLflow, which pins
    itself. Its environment lists each as the distribution installed here
    that provides it, at its installed version, rather than the training
    environment MLflow would infer: `onnxruntime` is `onnxruntime-gpu==...`
    where that is what's installed. `input_example` stores one Test set Item
    as the model's input example; the signature describes the input either
    way. `execution_providers` are the onnxruntime providers
    `mlflow.pyfunc` loads it with. The defaults keep the Candidate small and
    loadable with plain onnxruntime on any CPU.
    """

    requirements: tuple[str, ...] = ("onnxruntime", "numpy")
    input_example: bool = False
    execution_providers: tuple[str, ...] = ("CPUExecutionProvider",)

    def __post_init__(self) -> None:
        """Refuse a requirement no single installed distribution provides."""
        self.pinned_requirements()

    def pinned_requirements(self) -> list[str]:
        """Return `requirements` as `distribution==version`, as installed here."""
        providers = importlib.metadata.packages_distributions()
        pinned = []
        for module in self.requirements:
            distributions = sorted(set(providers.get(module, ())))
            if len(distributions) != 1:
                msg = (
                    f"Candidate requirement {module!r} needs one installed "
                    f"distribution providing it, found {distributions}"
                )
                raise ValueError(msg)
            [distribution] = distributions
            version = importlib.metadata.version(distribution)
            pinned.append(f"{distribution}=={version}")
        return pinned


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunOptions:
    """How a Study runs: every choice that is policy, the Project makes.

    `batch_size` is used when the Search Space doesn't tune it. `seed` seeds
    each Trial, plus its number: its weights, the order and Augmentations of
    its Training set, and dropout. `deterministic` is Lightning's
    `Trainer(deterministic=...)`: True makes CUDA ops deterministic and fails
    a Trial on an op that has no deterministic implementation; "warn" runs
    such an op and tags the Trial with it; False lets cuDNN choose faster
    algorithms whose results differ in the last bits from run to run.
    `sampler` and `pruner` are Optuna's: a pruner that never prunes is
    `optuna.pruners.NopPruner()`; under cross-validation it sees one step
    per fold, not per epoch. Each Study starts from a copy of `sampler`,
    so the same RunOptions runs the same Study twice. `sampler_seed` is the
    seed `sampler` was built with, or None if it wasn't seeded: Optuna's
    samplers don't expose it, so it is given here to be logged.
    `source_tags` are set on every run to say which code ran, as
    `source_tags(repo)` gives them. `trainer` holds further Lightning
    `Trainer` arguments, such as `limit_train_batches`, but not
    `deterministic`. `registration` is what the registered Candidate carries.
    `retrain_epochs` takes each fold's best epoch, counted from 0, and
    returns how many epochs a cross-validated Candidate retrains for;
    `median_best_epochs` unless the Project chooses another rule.
    """

    seed: int
    deterministic: bool | Literal["warn"]
    batch_size: int
    sampler: optuna.samplers.BaseSampler
    sampler_seed: int | None
    pruner: optuna.pruners.BasePruner
    bootstrap: Bootstrap
    source_tags: Mapping[str, str]
    accelerator: str = "auto"
    num_workers: int = 0
    trainer: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    registration: Registration = dataclasses.field(default_factory=Registration)
    retrain_epochs: Callable[[Sequence[int]], int] = median_best_epochs

    def __post_init__(self) -> None:
        """Refuse `deterministic` in `trainer`: it has its own field."""
        if "deterministic" in self.trainer:
            msg = "Pass deterministic as its own RunOptions field, not in trainer"
            raise ValueError(msg)


@dataclasses.dataclass(frozen=True)
class StudyResult:
    """What a Study produced: its run, and its Candidate scored on the Test set.

    `candidate_run_id` is the run the Candidate was trained in: its Trial's,
    or with cross-validation, the run that retrained it.
    `model_uri` is the registered version, `models:/<Experiment>/<version>`:
    an ONNX model that `mlflow.pyfunc.load_model` or any ONNX runtime loads.
    `candidate_checkpoint` is the Candidate's Lightning checkpoint, kept on
    disk only, to train further from.
    `test_metrics` are the Candidate's, as `test_<metric>`; `test_interval`
    is the declared objective's, with its Group-resampled interval.
    """

    study_run_id: str
    candidate_run_id: str
    candidate_trial: int
    candidate_checkpoint: pathlib.Path
    model_version: str
    model_uri: str
    test_metrics: dict[str, float]
    test_interval: ConfidenceInterval


def source_tags(repo: pathlib.Path) -> dict[str, str]:
    """Return the git commit at `repo`, and whether its tree has changes, as tags.

    If `repo` is not a git checkout or git is missing, warn, and tag both as
    `unknown`: a run is never left without saying which code ran.
    """
    try:
        commit = _git(repo, "rev-parse", "HEAD")
        changes = _git(repo, "status", "--porcelain")
    except (OSError, subprocess.CalledProcessError) as error:
        warnings.warn(
            f"No git commit for {repo}; runs are tagged {UNKNOWN!r}: {error}",
            stacklevel=2,
        )
        return {GIT_COMMIT_TAG: UNKNOWN, GIT_DIRTY_TAG: UNKNOWN}
    return {GIT_COMMIT_TAG: commit, GIT_DIRTY_TAG: str(bool(changes)).lower()}


def _git(repo: pathlib.Path, *args: str) -> str:
    completed = subprocess.run(  # noqa: S603 - fixed git arguments, no shell
        ["git", *args],  # noqa: S607 - git from PATH, as a person runs it
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


@dataclasses.dataclass(frozen=True)
class _Setting:
    """What every Study and Trial run of one Study shares."""

    declaration: ExperimentDeclaration
    store: ProjectStore
    client: MlflowClient
    experiment_id: str
    variant: DatasetVariant
    pipeline: DataPipeline
    built: BuiltPipeline
    components: TrainingComponents
    num_outputs: int
    datasets: Mapping[SetName, Dataset]
    options: RunOptions
    # With cross-validation: each fold's Training and Validation sets, and
    # every non-Test Record, to retrain the Candidate on. Else empty and None.
    folds: Sequence[Mapping[SetName, Dataset]] = ()
    non_test: Dataset | None = None

    @property
    def cross_validated(self) -> bool:
        """Return whether the declaration trains each Trial on folds."""
        return self.declaration.cross_validation is not None

    @property
    def monitor(self) -> str:
        """Return the Validation set metric the Study optimizes, as logged."""
        return f"val_{self.declaration.study.objective}"

    @property
    def mode(self) -> str:
        """Return `max` or `min`, as Lightning's callbacks take the direction."""
        return "max" if self.declaration.study.direction == "maximize" else "min"

    def tag_and_log(self, run_id: str, run_type: str) -> None:
        """Record on a run what produced it: data, declaration, pipeline, code."""
        declaration = self.declaration
        for key, value in {
            RUN_TYPE_TAG: run_type,
            "dataset_run_id": declaration.dataset_run_id,
            "architecture": str(declaration.architecture),
            **self.options.source_tags,
            **_software_and_device(self.options.accelerator),
        }.items():
            self.client.set_tag(run_id, key, value)
        self.client.log_inputs(
            run_id, datasets=[self.variant.dataset_input(INPUT_CONTEXT)]
        )
        self.client.log_dict(
            run_id, declaration.model_dump(mode="json"), DECLARATION_ARTIFACT
        )
        self.client.log_dict(run_id, self.pipeline.description(), PIPELINE_ARTIFACT)
        self.client.log_dict(run_id, self.components.description(), COMPONENTS_ARTIFACT)
        for key, value in {
            "input_shape": json.dumps(list(self.built.output_shape.tensor_shape)),
            "pipeline_hash": self.pipeline.hash,
            "training_components_hash": self.components.hash(),
            "seed": str(self.options.seed),
            "deterministic": str(self.options.deterministic).lower(),
        }.items():
            self.client.log_param(run_id, key, value)


def _software_and_device(accelerator: str) -> dict[str, str]:
    """Return what a run trains with: bit-for-bit results hold only on the same."""
    device = _device(accelerator)
    on_gpu = device.type == "cuda"
    return {
        "torch_version": torch.__version__,
        "cuda_version": str(torch.version.cuda),
        "cudnn_version": str(torch.backends.cudnn.version()),
        "device": torch.cuda.get_device_name(device) if on_gpu else "cpu",
    }


class _TrialLogger(MLFlowLogger):
    """Lightning's MLflow logger on a Trial run that `run` created and tags itself.

    `run` logs the Trial's hyperparameters as it chose them, so Lightning's
    copy of them is not logged a second time. A prefix is joined with `_`,
    as `fold_0_val_f1`, like every other metric name `run` logs.
    """

    LOGGER_JOIN_CHAR = "_"

    def log_hyperparams(self, params: object) -> None:
        """Log nothing: the Trial run already holds its hyperparameters."""


def run(  # noqa: PLR0913 - each argument is a Project's own choice
    declaration: ExperimentDeclaration,
    *,
    store: ProjectStore,
    item_store_root: pathlib.Path,
    classes: Sequence[str],
    num_outputs: int,
    components: TrainingComponents,
    options: RunOptions,
) -> StudyResult:
    """Run the declared Experiment's Study and return its Candidate.

    Runs `check` first unless `declaration.check` is False, then always
    checks the declaration against its Dataset Variant. Each Trial trains on
    the Training set with `components`, scored by the declared objective on
    the Validation set, or with cross-validation, on each of its k folds and
    scored by their mean; `classes` and `num_outputs` are as for `check`.
    Raise `SplitError` if the non-Test Records hold fewer Groups than folds.
    Raise `NoCandidateError` if no Trial completes; the Study run is then
    marked failed, as it is if a Trial raises.
    """
    if declaration.check:
        check(
            declaration,
            store=store,
            item_store_root=item_store_root,
            classes=classes,
            num_outputs=num_outputs,
        )
    try:
        variant = load_variant(store, declaration.dataset_run_id)
    except MlflowException as error:
        msg = f"The Project store holds no run {declaration.dataset_run_id}: {error}"
        raise VariantStoreError(msg) from error
    declaration.validate_variant(variant)

    pipeline = declaration.data_pipeline.build()
    built = pipeline.build()
    datasets = {
        set_name: variant.torch_dataset(
            set_name,
            item_store_root=item_store_root,
            pipeline=built.training
            if set_name is SetName.TRAINING
            else built.evaluation,
            classes=classes,
        )
        for set_name in SetName
    }
    folds, non_test = _cross_validation_sets(
        declaration, variant, built, item_store_root=item_store_root, classes=classes
    )
    # Cross-validation validates on its folds, so needs no Validation set.
    cross_validated = declaration.cross_validation is not None
    needed = [
        name for name in SetName if not (cross_validated and name is SetName.VALIDATION)
    ]
    empty = [str(name) for name in needed if len(datasets[name]) == 0]
    if empty:
        msg = f"Dataset Variant {variant.spec.name!r} has empty sets: {empty}"
        raise ValueError(msg)

    store.root.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=store.tracking_uri)
    setting = _Setting(
        declaration=declaration,
        store=store,
        client=client,
        experiment_id=store.experiment_id(client, declaration.name),
        variant=variant,
        pipeline=pipeline,
        built=built,
        components=components,
        num_outputs=num_outputs,
        datasets=datasets,
        options=options,
        folds=folds,
        non_test=non_test,
    )
    study_run_id = client.create_run(
        setting.experiment_id, run_name=f"study-{declaration.name}"
    ).info.run_id
    with terminating(client, study_run_id):
        setting.tag_and_log(study_run_id, STUDY_RUN)
        return _run_study(setting, study_run_id)


def _cross_validation_sets(
    declaration: ExperimentDeclaration,
    variant: DatasetVariant,
    built: BuiltPipeline,
    *,
    item_store_root: pathlib.Path,
    classes: Sequence[str],
) -> tuple[tuple[Mapping[SetName, Dataset], ...], Dataset | None]:
    """Return each fold's Training and Validation sets, and every non-Test Record.

    A fold's Training set and the non-Test Records run the training
    pipeline, with its Augmentations; a fold's Validation set, the
    evaluation pipeline. The folds are drawn once, with the declared seed or
    the variant's. Without cross-validation, return `((), None)`.
    """
    declared = declaration.cross_validation
    if declared is None:
        return (), None
    drawn = variant.folds(declared.k, seed=declared.seed)
    pipelines = {SetName.TRAINING: built.training, SetName.VALIDATION: built.evaluation}
    folds = tuple(
        {
            set_name: variant.fold_dataset(
                set_name,
                folds=drawn,
                fold=fold,
                item_store_root=item_store_root,
                pipeline=pipeline,
                classes=classes,
            )
            for set_name, pipeline in pipelines.items()
        }
        for fold in range(declared.k)
    )
    non_test = ConcatDataset(
        [
            variant.torch_dataset(
                set_name,
                item_store_root=item_store_root,
                pipeline=built.training,
                classes=classes,
            )
            for set_name in (SetName.TRAINING, SetName.VALIDATION)
        ]
    )
    return folds, non_test


def _run_study(setting: _Setting, study_run_id: str) -> StudyResult:
    declaration = setting.declaration
    options = setting.options
    study_name = f"{declaration.name}/{study_run_id}"
    setting.client.set_tag(study_run_id, "optuna_study_name", study_name)
    for key, value in _study_params(options).items():
        setting.client.log_param(study_run_id, key, value)
    study = optuna.create_study(
        study_name=study_name,
        storage=setting.store.optuna_storage,
        direction=declaration.study.direction,
        sampler=copy.deepcopy(options.sampler),
        pruner=options.pruner,
    )
    try:
        study.optimize(
            lambda trial: _run_trial(setting, study_run_id, trial),
            n_trials=declaration.study.n_trials,
        )
    finally:
        ops = [op for t in study.trials for op in t.user_attrs.get(OPS_ATTR, [])]
        _tag_reproducibility(setting, study_run_id, ops)
    if not study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
        msg = f"No Trial of Experiment {declaration.name!r} completed"
        raise NoCandidateError(msg)
    best = study.best_trial
    _clean_up_checkpoints(setting, study.trials, best.number)
    return _promote(setting, study_run_id, best)


def _study_params(options: RunOptions) -> dict[str, str]:
    """Return how the Study searched and scored, as the Study run's params."""
    bootstrap = options.bootstrap
    return {
        "sampler": type(options.sampler).__name__,
        "sampler_seed": str(options.sampler_seed).lower(),
        "pruner": type(options.pruner).__name__,
        "bootstrap_resamples": str(bootstrap.resamples),
        "bootstrap_confidence": str(bootstrap.confidence),
        "bootstrap_seed": str(bootstrap.seed),
    }


def _run_trial(setting: _Setting, study_run_id: str, trial: optuna.Trial) -> float:
    """Train one Trial in its own nested run; return its best objective value."""
    client = setting.client
    hyperparameters = setting.declaration.resolved_search_space().suggest(trial)
    run_id = client.create_run(
        setting.experiment_id,
        run_name=f"trial-{trial.number}",
        tags={MLFLOW_PARENT_RUN_ID: study_run_id, "trial_number": str(trial.number)},
    ).info.run_id
    folder = setting.store.checkpoints / study_run_id / f"trial-{trial.number}"
    trial.set_user_attr("mlflow_run_id", run_id)
    trial.set_user_attr("checkpoint_dir", str(folder))
    with terminating(client, run_id, finished_on=(optuna.TrialPruned,)):
        try:
            setting.tag_and_log(run_id, TRIAL_RUN)
            client.set_tag(run_id, "checkpoint_dir", str(folder))
            for key, value in hyperparameters.items():
                client.log_param(run_id, key, value)
            client.log_param(run_id, "trial_seed", _trial_seed(setting, trial))
            score = _train(setting, trial, run_id, folder, hyperparameters)
        except optuna.TrialPruned:
            # Lightning marks the run failed; `terminating` marks it finished.
            client.set_tag(run_id, "trial_state", TrialState.PRUNED.name)
            raise
        except BaseException:
            client.set_tag(run_id, "trial_state", TrialState.FAIL.name)
            raise
        client.log_metric(run_id, f"best_{setting.monitor}", score)
        client.set_tag(run_id, "trial_state", TrialState.COMPLETE.name)
    return score


def _trial_seed(
    setting: _Setting, trial: optuna.Trial | optuna.trial.FrozenTrial
) -> int:
    """Return the seed of one Trial: the Project's seed plus its number."""
    return setting.options.seed + trial.number


def _batch_size(setting: _Setting, hyperparameters: Mapping[str, Any]) -> int:
    return int(hyperparameters.get("batch_size", setting.options.batch_size))


def _train(
    setting: _Setting,
    trial: optuna.Trial,
    run_id: str,
    folder: pathlib.Path,
    hyperparameters: Mapping[str, Any],
) -> float:
    """Fit one Trial's network; return its Validation set objective value.

    Without cross-validation, that is its best value, and Optuna may prune
    the Trial after any epoch. With it, the mean of its folds' best values.
    """
    with _reproducibility(setting, run_id) as ops:
        try:
            if not setting.cross_validated:
                score, _epoch = _fit(
                    setting,
                    trial,
                    run_id,
                    folder=folder,
                    hyperparameters=hyperparameters,
                    datasets=setting.datasets,
                    ops=ops,
                    prune_each_epoch=True,
                )
                return score
            return _cross_validate(
                setting,
                trial,
                run_id,
                folder=folder,
                hyperparameters=hyperparameters,
                ops=ops,
            )
        finally:
            trial.set_user_attr(OPS_ATTR, ops)


def _cross_validate(  # noqa: PLR0913 - _train's arguments, and its ops
    setting: _Setting,
    trial: optuna.Trial,
    run_id: str,
    *,
    folder: pathlib.Path,
    hyperparameters: Mapping[str, Any],
    ops: list[str],
) -> float:
    """Fit one network per fold; return the mean of their best objective values.

    The running mean is reported to Optuna after each fold, which may prune
    the Trial before the next. Each fold's best score and best epoch are
    logged on the Trial run.
    """
    client = setting.client
    scores: list[float] = []
    epochs: list[int] = []
    for fold, datasets in enumerate(setting.folds):
        score, epoch = _fit(
            setting,
            trial,
            run_id,
            folder=folder / f"fold-{fold}",
            hyperparameters=hyperparameters,
            datasets=datasets,
            ops=ops,
            prune_each_epoch=False,
            prefix=f"fold_{fold}",
        )
        scores.append(score)
        epochs.append(epoch)
        client.log_metric(run_id, f"fold_{fold}_best_{setting.monitor}", score)
        client.log_metric(run_id, f"fold_{fold}_best_epoch", epoch)
        trial.set_user_attr(FOLD_EPOCHS_ATTR, epochs)
        trial.report(float(np.mean(scores)), step=fold)
        if trial.should_prune():
            msg = f"Trial {trial.number} pruned after fold {fold}"
            raise optuna.TrialPruned(msg)
    return float(np.mean(scores))


def _network(
    setting: _Setting, hyperparameters: Mapping[str, Any]
) -> L.LightningModule:
    """Return a fresh network of the declared Architecture with `hyperparameters`."""
    architecture = setting.declaration.architecture_class()
    return architecture(
        input_shape=setting.built.output_shape.tensor_shape,
        num_outputs=setting.num_outputs,
        components=setting.components,
        **hyperparameters,
    )


def _fit(  # noqa: PLR0913 - one fit: its Trial, run, data, and where it writes
    setting: _Setting,
    trial: optuna.Trial,
    run_id: str,
    *,
    folder: pathlib.Path,
    hyperparameters: Mapping[str, Any],
    datasets: Mapping[SetName, Dataset],
    ops: list[str],
    prune_each_epoch: bool,
    prefix: str = "",
) -> tuple[float, int]:
    """Fit one network from fresh weights; return its best objective value and epoch.

    The network is seeded with the Trial's seed, so every fold of a Trial
    starts from the same weights. Its curves are logged on `run_id`, each
    metric prefixed `<prefix>_` if `prefix` is given. With
    `prune_each_epoch`, Optuna may prune the Trial after any epoch. Ops that
    warned they are nondeterministic are added to `ops`.
    """
    L.seed_everything(_trial_seed(setting, trial), workers=True, verbose=False)
    model = _network(setting, hyperparameters)
    best = ModelCheckpoint(
        dirpath=folder,
        filename=BEST_CHECKPOINT,
        monitor=setting.monitor,
        mode=setting.mode,
        save_top_k=1,
        enable_version_counter=False,
    )
    lag = ModelCheckpoint(
        dirpath=folder,
        filename=LAG_CHECKPOINT,
        every_n_epochs=setting.declaration.training.lag_every_epochs,
        save_top_k=1,
        enable_version_counter=False,
    )
    callbacks = [
        best,
        lag,
        EarlyStopping(
            monitor=setting.monitor,
            mode=setting.mode,
            patience=setting.declaration.training.early_stopping_patience,
        ),
    ]
    if prune_each_epoch:
        callbacks.append(
            PyTorchLightningPruningCallback(trial, monitor=setting.monitor)
        )
    trainer = _trainer(
        setting,
        run_id,
        folder,
        max_epochs=setting.declaration.training.max_epochs,
        callbacks=callbacks,
        prefix=prefix,
    )
    batch_size = _batch_size(setting, hyperparameters)
    with _nondeterministic_ops(ops):
        trainer.fit(
            model,
            train_dataloaders=_loader(
                datasets[SetName.TRAINING], setting, batch_size, shuffle=True
            ),
            val_dataloaders=_loader(datasets[SetName.VALIDATION], setting, batch_size),
        )
    if best.best_model_score is None:
        msg = f"Trial {trial.number} finished training without a {setting.monitor}"
        raise RuntimeError(msg)
    return float(best.best_model_score), _epoch_of(pathlib.Path(best.best_model_path))


def _trainer(  # noqa: PLR0913 - where it logs and writes, and how long it trains
    setting: _Setting,
    run_id: str,
    folder: pathlib.Path,
    *,
    max_epochs: int,
    callbacks: Sequence[L.Callback] = (),
    prefix: str = "",
) -> L.Trainer:
    """Return a Trainer logging to `run_id`, with the Project's Trainer settings.

    With no callbacks, it saves no checkpoints of its own.
    """
    options = setting.options
    return L.Trainer(
        **{
            "max_epochs": max_epochs,
            "accelerator": options.accelerator,
            "logger": _TrialLogger(
                tracking_uri=setting.store.tracking_uri, run_id=run_id, prefix=prefix
            ),
            "callbacks": list(callbacks),
            "enable_checkpointing": bool(callbacks),
            "default_root_dir": folder,
            "deterministic": options.deterministic,
            **options.trainer,
        }
    )


@contextlib.contextmanager
def _reproducibility(setting: _Setting, run_id: str) -> Iterator[list[str]]:
    """Yield a list to gather nondeterministic ops in; then tag `run_id` with them."""
    ops: list[str] = []
    try:
        yield ops
    finally:
        _tag_reproducibility(setting, run_id, ops)


def _epoch_of(checkpoint: pathlib.Path) -> int:
    """Return the epoch, counted from 0, a Lightning checkpoint was saved at."""
    saved = torch.load(
        checkpoint, map_location="cpu", weights_only=False
    )  # our own file
    return int(saved["epoch"])


@contextlib.contextmanager
def _nondeterministic_ops(ops: list[str]) -> Iterator[None]:
    """Add to `ops` each op that warned it has no deterministic implementation.

    Only `deterministic="warn"` gives such warnings. Every warning caught is
    shown again afterwards, each such op's once; only once the warnings are
    no longer caught, or showing one would catch it again.
    """
    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as recorded:
            warnings.filterwarnings("always", message=f".*{NONDETERMINISTIC}")
            caught = recorded
            yield
    finally:
        for warning in caught:
            message = str(warning.message)
            if NONDETERMINISTIC in message:
                op = message.split(NONDETERMINISTIC, 1)[0]
                if op in ops:
                    continue
                ops.append(op)
            warnings.showwarning(
                warning.message, warning.category, warning.filename, warning.lineno
            )


def _tag_reproducibility(setting: _Setting, run_id: str, ops: Sequence[str]) -> None:
    """Tag whether training again from the run's seed gives the same weights.

    It does if PyTorch used deterministic algorithms throughout, cuDNN didn't
    benchmark its pick of them, and every Augmentation can be reseeded. What
    is read is PyTorch's own setting, as the Trainer left it, not the one
    asked for. `nondeterministic_ops` names the ops that ran without a
    deterministic implementation under "warn"; without determinism, none
    are checked.
    """
    checked = torch.are_deterministic_algorithms_enabled()
    benchmarked = torch.backends.cudnn.benchmark
    unseeded = [
        stage.name
        for stage in setting.built.stages
        if stage.kind == StageKind.AUGMENTATION and stage.reseed is None
    ]
    reproducible = checked and not benchmarked and not ops and not unseeded
    found = ",".join(sorted(set(ops))) or "none"
    for key, value in {
        "reproducible": str(reproducible).lower(),
        "nondeterministic_ops": found if checked else "unchecked",
        "cudnn_benchmark": str(benchmarked).lower(),
        "unseeded_augmentations": ",".join(unseeded) or "none",
    }.items():
        setting.client.set_tag(run_id, key, value)


def _loader(
    dataset: Dataset, setting: _Setting, batch_size: int, *, shuffle: bool = False
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=setting.options.num_workers,
    )


def _clean_up_checkpoints(
    setting: _Setting, trials: Sequence[optuna.trial.FrozenTrial], best: int
) -> None:
    """Delete the checkpoints of completed Trials that lost.

    Pruned Trials' go too, unless the declaration keeps them. Each Trial run
    is tagged `checkpoints`: `deleted`, or what is on disk (`_on_disk`).
    """
    keep_pruned = setting.declaration.training.keep_pruned_checkpoints
    for trial in trials:
        if trial.number == best or "checkpoint_dir" not in trial.user_attrs:
            continue
        deleted = trial.state is TrialState.COMPLETE or (
            trial.state is TrialState.PRUNED and not keep_pruned
        )
        folder = pathlib.Path(trial.user_attrs["checkpoint_dir"])
        if deleted:
            shutil.rmtree(folder, ignore_errors=True)
        setting.client.set_tag(
            trial.user_attrs["mlflow_run_id"],
            "checkpoints",
            "deleted" if deleted else _on_disk(folder),
        )


def _on_disk(folder: pathlib.Path) -> str:
    """Return `kept` if `folder`, or a fold's folder in it, holds a checkpoint.

    Else `none`.

    A Trial pruned at its first validation is stopped before any is saved.
    """
    return "kept" if any(folder.rglob("*.ckpt")) else "none"


def _promote(
    setting: _Setting, study_run_id: str, best: optuna.trial.FrozenTrial
) -> StudyResult:
    """Score the Candidate on the Test set and register it.

    The Candidate is the best Trial's network or, with cross-validation, its
    hyperparameters retrained on every non-Test Record (`_retrain`).
    """
    client = setting.client
    declaration = setting.declaration
    if setting.cross_validated:
        run_id, checkpoint = _retrain(setting, study_run_id, best)
        best_run_id = best.user_attrs["mlflow_run_id"]
        client.set_tag(best_run_id, RETRAINED_AS_TAG, run_id)
        # The Candidate trained afresh, so the best Trial's folds aren't needed.
        shutil.rmtree(best.user_attrs["checkpoint_dir"], ignore_errors=True)
        client.set_tag(best_run_id, "checkpoints", "deleted")
    else:
        run_id = best.user_attrs["mlflow_run_id"]
        checkpoint = (
            pathlib.Path(best.user_attrs["checkpoint_dir"]) / f"{BEST_CHECKPOINT}.ckpt"
        )
    metrics, interval = _score_on_test_set(setting, checkpoint, best.params)
    objective = f"test_{declaration.study.objective}"
    scores = {
        **metrics,
        f"{objective}_ci_low": interval.low,
        f"{objective}_ci_high": interval.high,
    }
    for target in (run_id, study_run_id):
        for key, value in scores.items():
            client.log_metric(target, key, value)
    for key, value in best.params.items():
        client.log_param(study_run_id, key, value)
    client.set_tag(study_run_id, "candidate_run_id", run_id)
    client.set_tag(study_run_id, "candidate_trial", str(best.number))
    client.set_tag(run_id, CANDIDATE_TAG, "true")
    client.set_tag(run_id, "checkpoints", "kept")

    version = _register(
        setting,
        run_id,
        checkpoint,
        tags={
            CANDIDATE_TAG: "true",
            "study_run_id": study_run_id,
            "dataset_run_id": declaration.dataset_run_id,
            "architecture": str(declaration.architecture),
            **{key: str(value) for key, value in scores.items()},
        },
    )
    return StudyResult(
        study_run_id=study_run_id,
        candidate_run_id=run_id,
        candidate_trial=best.number,
        candidate_checkpoint=checkpoint,
        model_version=str(version.version),
        model_uri=f"models:/{declaration.name}/{version.version}",
        test_metrics=metrics,
        test_interval=interval,
    )


def _retrain(
    setting: _Setting, study_run_id: str, best: optuna.trial.FrozenTrial
) -> tuple[str, pathlib.Path]:
    """Retrain the best Trial's hyperparameters on every non-Test Record.

    It trains from fresh weights with the best Trial's seed, for as many
    epochs as `RunOptions.retrain_epochs` gives from its folds' best epochs,
    with no Validation set, so nothing stops it early. It runs in its own
    `candidate` run nested in the Study run. Return that run's ID and the
    checkpoint saved when it ends.
    """
    if setting.non_test is None:
        msg = "Only a cross-validated Study retrains its Candidate"
        raise RuntimeError(msg)
    client = setting.client
    options = setting.options
    fold_best_epochs = best.user_attrs[FOLD_EPOCHS_ATTR]
    epochs = options.retrain_epochs(fold_best_epochs)
    seed = _trial_seed(setting, best)
    run_id = client.create_run(
        setting.experiment_id,
        run_name=f"candidate-trial-{best.number}",
        tags={MLFLOW_PARENT_RUN_ID: study_run_id, "trial_number": str(best.number)},
    ).info.run_id
    folder = setting.store.checkpoints / study_run_id / CANDIDATE_RUN
    checkpoint = folder / f"{CANDIDATE_CHECKPOINT}.ckpt"
    rule = options.retrain_epochs
    with terminating(client, run_id):
        setting.tag_and_log(run_id, CANDIDATE_RUN)
        client.set_tag(run_id, "checkpoint_dir", str(folder))
        for key, value in {
            **best.params,
            "trial_seed": seed,
            EPOCHS_PARAM: epochs,
            EPOCHS_RULE_PARAM: getattr(rule, "__name__", repr(rule)),
            FOLD_EPOCHS_ATTR: json.dumps(fold_best_epochs),
        }.items():
            client.log_param(run_id, key, value)
        L.seed_everything(seed, workers=True, verbose=False)
        model = _network(setting, best.params)
        trainer = _trainer(setting, run_id, folder, max_epochs=epochs)
        loader = _loader(
            setting.non_test, setting, _batch_size(setting, best.params), shuffle=True
        )
        with _reproducibility(setting, run_id) as ops, _nondeterministic_ops(ops):
            trainer.fit(model, train_dataloaders=loader)
        trainer.save_checkpoint(checkpoint)
    return run_id, checkpoint


def _register(
    setting: _Setting,
    run_id: str,
    checkpoint: pathlib.Path,
    tags: Mapping[str, str],
) -> ModelVersion:
    """Log the Candidate as an MLflow ONNX model and register it.

    The Architecture is rebuilt from `checkpoint` without the Training
    Components and exported to ONNX with a dynamic batch axis, so any ONNX
    runtime loads it for any batch size: no pickle, no ML Framework. Its
    signature comes from one real Test set Item; its environment, input
    example and execution providers are as the Project's `Registration`
    says. The registered model is named after the Experiment; each Study adds a
    version. It is saved and logged through the client, so MLflow's global
    tracking and registry URIs are untouched. The Lightning checkpoint stays
    on disk only.
    """
    architecture = setting.declaration.architecture_class()
    model = architecture.load_from_checkpoint(checkpoint, map_location="cpu").eval()
    features, _label = setting.datasets[SetName.TEST][0]
    item = features.unsqueeze(0)
    with torch.no_grad():
        outputs = model(item).numpy()
    exported = torch.onnx.export(
        model,
        (item,),
        dynamo=True,
        input_names=[ONNX_INPUT],
        output_names=[ONNX_OUTPUT],
        dynamic_shapes=({0: torch.export.Dim(BATCH_AXIS, min=1)},),
        verbose=False,
    )
    if exported is None:
        msg = f"Exporting Architecture {architecture.name!r} to ONNX gave no model"
        raise RuntimeError(msg)
    client = setting.client
    registration = setting.options.registration
    with tempfile.TemporaryDirectory() as folder:
        saved = pathlib.Path(folder) / CANDIDATE_MODEL
        mlflow.onnx.save_model(
            exported.model_proto,
            saved,
            signature=infer_signature(item.numpy(), outputs),
            input_example=item.numpy() if registration.input_example else None,
            pip_requirements=registration.pinned_requirements(),
            onnx_execution_providers=list(registration.execution_providers),
            save_as_external_data=False,
        )
        client.log_artifacts(run_id, str(saved), CANDIDATE_MODEL)
    name = setting.declaration.name
    try:
        client.create_registered_model(name)
    except MlflowException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    artifact_uri = client.get_run(run_id).info.artifact_uri
    return client.create_model_version(
        name, source=f"{artifact_uri}/{CANDIDATE_MODEL}", run_id=run_id, tags=tags
    )


def _device(accelerator: str) -> torch.device:
    use_gpu = accelerator != "cpu" and torch.cuda.is_available()
    return torch.device("cuda" if use_gpu else "cpu")


def _score_on_test_set(
    setting: _Setting, checkpoint: pathlib.Path, hyperparameters: Mapping[str, Any]
) -> tuple[dict[str, float], ConfidenceInterval]:
    """Return the Candidate's Test set metrics, and the objective's interval.

    The interval resamples whole Groups of the Test set (`group_bootstrap`).
    """
    architecture = setting.declaration.architecture_class()
    device = _device(setting.options.accelerator)
    model = architecture.load_from_checkpoint(
        checkpoint, map_location=device, components=setting.components
    ).eval()
    loader = _loader(
        setting.datasets[SetName.TEST], setting, _batch_size(setting, hyperparameters)
    )
    outputs, targets = [], []
    with torch.no_grad():
        for features, labels in loader:
            outputs.append(model(features.to(device)).cpu())
            targets.append(labels)
    output, target = torch.cat(outputs), torch.cat(targets)

    components = setting.components
    collection = components.metrics.collection("test")
    collection.update(*components.metrics.prepare(output, target))
    metrics = {key: float(value) for key, value in collection.compute().items()}
    metrics["test_loss"] = float(components.loss.compute(output, target))

    manifest = setting.variant.manifest
    groups = effective_groups(manifest)[manifest["set"] == SetName.TEST.value]
    bootstrap = setting.options.bootstrap
    interval = group_bootstrap(
        _statistic(components, setting.declaration.study.objective, output, target),
        groups.tolist(),
        resamples=bootstrap.resamples,
        confidence=bootstrap.confidence,
        seed=bootstrap.seed,
    )
    return metrics, interval


def _statistic(
    components: TrainingComponents,
    objective: str,
    output: torch.Tensor,
    target: torch.Tensor,
) -> Callable[[np.ndarray], float]:
    """Return the objective, as a function of which Test set examples to score."""
    if objective == "loss":
        return lambda indices: float(
            components.loss.compute(output[indices], target[indices])
        )
    metric = components.metrics.make()[objective]

    def score(indices: np.ndarray) -> float:
        metric.reset()
        metric.update(*components.metrics.prepare(output[indices], target[indices]))
        return float(metric.compute())

    return score
