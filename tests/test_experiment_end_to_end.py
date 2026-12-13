"""Each declared Experiment, end to end through page-flip's `run` (#48).

The ML Framework's tests cover `run()` with their own declaration, Training
Components and options. These run every declaration under `experiments/`
through `page_flip_recognition.experiment.run` with page-flip's own
Architecture, Data Pipeline, Training Components and `run_options()`, so a
broken Project setup fails CI before anyone submits a Study. Only the budget
is cut: two Trials of one epoch, on CPU, so one Trial loses and its
checkpoints are cleaned up.

Each runs on a Dataset Variant finalized, in a temporary Project store, from
the committed fixture Frames. A declaration names its own finalized Dataset
Variant by run ID, which only page-flip's real Project store holds, so each is
pointed at the fixture variant instead. The declarations are read when the
tests are collected, so a new one is run with no test code of its own, and CI
needs no `data/` or `outputs/` folder.
"""

import dataclasses
import pathlib
import shutil

import mlflow
import numpy as np
import pytest
from conftest import EXPERIMENTS, FIXTURE
from ml_framework.experiments import ExperimentDeclaration, StudyResult
from ml_framework.profile import SetName
from ml_framework.project_store import ProjectStore
from ml_framework.variants import DATASETS_EXPERIMENT, VariantSpec
from mlflow import MlflowClient
from mlflow.entities import Run

from page_flip_recognition.dataset_profile import PROFILE_POLICY
from page_flip_recognition.dataset_variants import SEED, build_variants
from page_flip_recognition.experiment import load, run, run_options
from page_flip_recognition.training_components import NUM_OUTPUTS

# Each committed fixture Frame is stored as this many Duplicates, each in a
# Recording of its own, so a grouped 70/10/20 Split has Recordings for every
# set: 3 Recordings become 30.
DUPLICATES = 10
# Two Trials, so one is the Candidate and the other loses.
TRIALS = 2
STRATEGY = next(
    strategy
    for strategy in PROFILE_POLICY.split_strategies
    if strategy.name == "70/10/20"
)


@pytest.fixture(scope="module")
def source_root(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Store each fixture Frame as `DUPLICATES` Duplicates, in page-flip's layout.

    `<wave>/<label>/<prefix>_<index>.jpg` becomes `<prefix>d<n>_<index>`, so
    each Duplicate is grouped as a Recording of its own and keeps its Wave and
    label. Their content is the same, so the Test set scores say nothing about
    learning: only that `run` scores and logs them.
    """
    root = tmp_path_factory.mktemp("source")
    for frame in sorted(FIXTURE.glob("*/*/*.jpg")):
        relative = frame.relative_to(FIXTURE)
        prefix, index = frame.stem.split("_")
        for duplicate in range(DUPLICATES):
            target = root / relative.parent / f"{prefix}d{duplicate}_{index}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(frame, target)
    return root


def _cut_budget(
    declaration: ExperimentDeclaration, run_id: str
) -> ExperimentDeclaration:
    """Return `declaration` on the fixture variant, as `TRIALS` Trials of one epoch.

    Validated again, as page-flip's own class, so the cut is a declaration
    page-flip accepts.
    """
    fields = declaration.model_dump(mode="json")
    return type(declaration).model_validate(
        fields
        | {
            "dataset_run_id": run_id,
            "study": fields["study"] | {"n_trials": TRIALS},
            "training": fields["training"]
            | {"max_epochs": 1, "early_stopping_patience": 1, "lag_every_epochs": 1},
        }
    )


@dataclasses.dataclass(frozen=True)
class FixtureStudy:
    """One declaration's Study, run on the fixture variant."""

    declaration: ExperimentDeclaration
    store: ProjectStore
    result: StudyResult
    variant_run_id: str

    @property
    def client(self) -> MlflowClient:
        """Return a client on the temporary Project store."""
        return MlflowClient(tracking_uri=self.store.tracking_uri)

    @property
    def input_shape(self) -> tuple[int, ...]:
        """Return the shape of one Frame out of the declared Data Pipeline."""
        built = self.declaration.data_pipeline.build().build()
        return tuple(built.output_shape.tensor_shape)

    def runs(self) -> list[Run]:
        """Return every run in the temporary Project store, in any experiment."""
        experiments = self.client.search_experiments()
        return self.client.search_runs([found.experiment_id for found in experiments])


@pytest.fixture(scope="module", params=EXPERIMENTS, ids=lambda path: path.stem)
def fixture_study(
    request: pytest.FixtureRequest,
    source_root: pathlib.Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> FixtureStudy:
    """Run one declaration through page-flip's `run`, cut to two CPU Trials.

    The fixture variant is 70/10/20 grouped by Recording, in the Unit the
    declaration's Architecture takes. Its Dataset Profile marks it not viable
    (too few Frames for page-flip's policy), so the test opts in to that.
    Every run option is page-flip's except the accelerator.
    """
    root = tmp_path_factory.mktemp(request.param.stem)
    store = ProjectStore(root / "store")
    item_store = root / "item-store"
    declared = load(request.param)
    spec = VariantSpec(
        name="fixture-frames",
        unit=declared.architecture_class().unit,
        strategy=STRATEGY,
        seed=SEED,
        allow_unviable_strategy=True,
    )
    [variant] = build_variants(source_root, item_store, store, embed=None, specs=[spec])
    assert variant.run_id is not None
    declaration = _cut_budget(declared, variant.run_id)

    result = run(
        declaration,
        store=store,
        item_store_root=item_store,
        options=dataclasses.replace(run_options(), accelerator="cpu"),
    )
    return FixtureStudy(
        declaration=declaration,
        store=store,
        result=result,
        variant_run_id=variant.run_id,
    )


def test_one_study_run_holds_its_nested_trial_runs_and_nothing_else(
    fixture_study: FixtureStudy,
) -> None:
    """Lightning logs into the Trial runs `run` creates, so no extra run appears.

    Counted across every experiment in the store: besides the Study and its
    Trials, it holds only the fixture variant's own run.
    """
    result = fixture_study.result
    by_type: dict[str, list[Run]] = {}
    runs = fixture_study.runs()
    for found in runs:
        by_type.setdefault(found.data.tags.get("run_type", ""), []).append(found)

    assert sorted(by_type) == ["dataset", "study", "trial"]
    [dataset] = by_type["dataset"]
    [study] = by_type["study"]
    trials = by_type["trial"]
    assert dataset.info.run_id == fixture_study.variant_run_id
    assert fixture_study.client.get_experiment(dataset.info.experiment_id).name == (
        DATASETS_EXPERIMENT
    )
    assert study.info.run_id == result.study_run_id
    assert len(trials) == TRIALS
    assert result.candidate_run_id in {trial.info.run_id for trial in trials}
    assert {trial.data.tags["mlflow.parentRunId"] for trial in trials} == {
        result.study_run_id
    }
    assert {found.info.status for found in runs} == {"FINISHED"}


def test_one_candidate_is_registered_and_loads_through_pyfunc(
    fixture_study: FixtureStudy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One Flip logit per Frame, from the registered ONNX model."""
    client = fixture_study.client
    [version] = client.search_model_versions(
        f"name = '{fixture_study.declaration.name}'"
    )
    assert version.tags["candidate"] == "true"
    assert version.run_id == fixture_study.result.candidate_run_id

    monkeypatch.setenv("MLFLOW_TRACKING_URI", fixture_study.store.tracking_uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", fixture_study.store.tracking_uri)
    model = mlflow.pyfunc.load_model(fixture_study.result.model_uri)
    input_shape = fixture_study.input_shape
    batch = np.zeros((2, *input_shape), dtype=np.float32)

    assert _signature_shape(model) == [-1, *input_shape]  # any batch size
    assert model.predict(batch)["outputs"].shape == (2, NUM_OUTPUTS)


def _signature_shape(model: mlflow.pyfunc.PyFuncModel) -> list[int]:
    """Return the model signature's one input shape."""
    [spec] = model.metadata.get_input_schema().inputs
    return list(spec.shape)


def test_test_set_metrics_and_the_bootstrap_interval_are_logged(
    fixture_study: FixtureStudy,
) -> None:
    """On the Study run and the Candidate's Trial run, for every declared metric."""
    study = fixture_study.declaration.study
    objective = f"{SetName.TEST}_{study.objective}"
    expected = {
        f"{SetName.TEST}_{metric}"
        for metric in (study.objective, *study.additional_metrics)
    } | {f"{objective}_ci_low", f"{objective}_ci_high"}
    interval = fixture_study.result.test_interval

    for run_id in (
        fixture_study.result.study_run_id,
        fixture_study.result.candidate_run_id,
    ):
        metrics = fixture_study.client.get_run(run_id).data.metrics
        assert expected <= set(metrics)
        assert metrics[f"{objective}_ci_low"] == interval.low
        assert metrics[f"{objective}_ci_high"] == interval.high
    assert interval.low <= interval.estimate <= interval.high
    assert interval.confidence == run_options().bootstrap.confidence


def test_only_the_candidates_checkpoints_are_left(fixture_study: FixtureStudy) -> None:
    """The Candidate's `best` checkpoint stays; the losing Trial's are deleted.

    Every Trial run stays, tagged with what happened to its checkpoints.
    """
    result = fixture_study.result
    client = fixture_study.client
    study_folder = fixture_study.store.checkpoints / result.study_run_id
    trials = [
        found
        for found in fixture_study.runs()
        if found.data.tags.get("run_type") == "trial"
    ]
    [candidate] = [t for t in trials if t.info.run_id == result.candidate_run_id]
    losers = [t for t in trials if t.info.run_id != result.candidate_run_id]

    assert result.candidate_checkpoint.is_file()
    assert result.candidate_checkpoint.name == "best.ckpt"
    assert result.candidate_checkpoint.parent == pathlib.Path(
        candidate.data.tags["checkpoint_dir"]
    )
    assert candidate.data.tags["checkpoints"] == "kept"
    assert len(losers) == TRIALS - 1
    for loser in losers:
        assert not pathlib.Path(loser.data.tags["checkpoint_dir"]).exists()
        assert client.get_run(loser.info.run_id).data.tags["checkpoints"] == "deleted"
    assert list(study_folder.iterdir()) == [result.candidate_checkpoint.parent]
