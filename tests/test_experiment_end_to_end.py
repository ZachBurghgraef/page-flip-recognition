"""Each declared Experiment, end to end through page-flip's `run` (#48).

The ML Framework's tests cover `run()` with their own declaration, Training
Components and options. These run every declaration under `experiments/`
through `page_flip_recognition.experiment.run` with page-flip's own
Architecture, Data Pipeline, Training Components and `run_options()`, so a
broken Project setup fails CI before anyone submits a Study. Only the budget
is cut: one Trial of one epoch, on CPU.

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
from typing import Any

import mlflow
import numpy as np
import pytest
from ml_framework.experiments import ExperimentDeclaration, StudyResult
from ml_framework.profile import SetName
from ml_framework.project_store import ProjectStore
from ml_framework.variants import VariantSpec
from mlflow import MlflowClient
from mlflow.entities import Run

from page_flip_recognition import paths
from page_flip_recognition.dataset_profile import PROFILE_POLICY
from page_flip_recognition.dataset_variants import SEED, build_variants
from page_flip_recognition.experiment import load, run, run_options
from page_flip_recognition.training_components import NUM_OUTPUTS

EXPERIMENTS = sorted((paths.REPO_ROOT / "experiments").glob("*.py"))
FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "source_dataset"
# Each committed fixture Frame is copied into this many Recordings, so a
# grouped 70/10/20 Split has Recordings for every set: 3 Recordings become 30.
COPIES = 10
STRATEGY = next(
    strategy
    for strategy in PROFILE_POLICY.split_strategies
    if strategy.name == "70/10/20"
)


@pytest.fixture(scope="module")
def source_root(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Copy each fixture Frame into `COPIES` Recordings, in page-flip's layout.

    `<wave>/<label>/<prefix>_<index>.jpg` becomes `<prefix>c<copy>_<index>`,
    so each copy is a Recording of its own and keeps its Wave and label.
    """
    root = tmp_path_factory.mktemp("source")
    for frame in sorted(FIXTURE.glob("*/*/*.jpg")):
        relative = frame.relative_to(FIXTURE)
        prefix, index = frame.stem.split("_")
        for copy in range(COPIES):
            target = root / relative.parent / f"{prefix}c{copy}_{index}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(frame, target)
    return root


def _cut_budget(declaration: ExperimentDeclaration, run_id: str) -> Any:  # noqa: ANN401
    """Return `declaration` on the fixture variant, as one Trial of one epoch.

    Validated again, as page-flip's own class, so the cut is a declaration
    page-flip accepts.
    """
    fields = declaration.model_dump(mode="json")
    return type(declaration).model_validate(
        fields
        | {
            "dataset_run_id": run_id,
            "study": fields["study"] | {"n_trials": 1},
            "training": fields["training"]
            | {"max_epochs": 1, "early_stopping_patience": 1, "lag_every_epochs": 1},
        }
    )


@dataclasses.dataclass(frozen=True)
class Studied:
    """One declaration's Study, run on the fixture variant."""

    declaration: ExperimentDeclaration
    store: ProjectStore
    result: StudyResult

    @property
    def client(self) -> MlflowClient:
        """Return a client on the temporary Project store."""
        return MlflowClient(tracking_uri=self.store.tracking_uri)

    def runs(self) -> list[Run]:
        """Return every run of the declared Experiment."""
        experiment = self.client.get_experiment_by_name(self.declaration.name)
        assert experiment is not None
        return self.client.search_runs([experiment.experiment_id])


@pytest.fixture(scope="module", params=EXPERIMENTS, ids=lambda path: path.stem)
def studied(
    request: pytest.FixtureRequest,
    source_root: pathlib.Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Studied:
    """Run one declaration through page-flip's `run`, cut to one CPU Trial.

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
    return Studied(declaration=declaration, store=store, result=result)


def test_one_study_run_holds_one_nested_trial_run_and_nothing_else(
    studied: Studied,
) -> None:
    """Lightning logs into the Trial run `run` creates, so no extra run appears."""
    runs = studied.runs()
    by_type = {found.data.tags["run_type"]: found for found in runs}

    assert len(runs) == len(by_type) == 2  # noqa: PLR2004 - one Study, one Trial
    assert sorted(by_type) == ["study", "trial"]
    assert by_type["study"].info.run_id == studied.result.study_run_id
    assert by_type["trial"].info.run_id == studied.result.candidate_run_id
    assert by_type["trial"].data.tags["mlflow.parentRunId"] == (
        studied.result.study_run_id
    )
    assert {found.info.status for found in runs} == {"FINISHED"}


def test_one_candidate_is_registered_and_loads_through_pyfunc(
    studied: Studied,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One Flip logit per Frame, from the registered ONNX model."""
    client = studied.client
    [version] = client.search_model_versions(f"name = '{studied.declaration.name}'")
    assert version.tags["candidate"] == "true"
    assert version.run_id == studied.result.candidate_run_id

    monkeypatch.setenv("MLFLOW_TRACKING_URI", studied.store.tracking_uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", studied.store.tracking_uri)
    model = mlflow.pyfunc.load_model(studied.result.model_uri)
    shape = _signature_shape(model)
    batch = np.zeros((2, *_input_shape(studied)), dtype=np.float32)

    assert shape == [-1, *_input_shape(studied)]  # any batch size
    assert model.predict(batch)["outputs"].shape == (2, NUM_OUTPUTS)


def _signature_shape(model: mlflow.pyfunc.PyFuncModel) -> list[int]:
    """Return the model signature's one input shape."""
    [spec] = model.metadata.get_input_schema().inputs
    return list(spec.shape)


def _input_shape(studied: Studied) -> tuple[int, ...]:
    built = studied.declaration.data_pipeline.build().build()
    return tuple(built.output_shape.tensor_shape)


def test_test_set_metrics_and_the_bootstrap_interval_are_logged(
    studied: Studied,
) -> None:
    """On the Study run and the Candidate's Trial run, for every declared metric."""
    study = studied.declaration.study
    objective = f"{SetName.TEST}_{study.objective}"
    expected = {
        f"{SetName.TEST}_{metric}"
        for metric in (study.objective, *study.additional_metrics)
    } | {f"{objective}_ci_low", f"{objective}_ci_high"}
    interval = studied.result.test_interval

    for run_id in (studied.result.study_run_id, studied.result.candidate_run_id):
        metrics = studied.client.get_run(run_id).data.metrics
        assert expected <= set(metrics)
        assert metrics[f"{objective}_ci_low"] == interval.low
        assert metrics[f"{objective}_ci_high"] == interval.high
    assert interval.low <= interval.estimate <= interval.high
    assert interval.confidence == run_options().bootstrap.confidence


def test_only_the_candidates_checkpoints_are_left(studied: Studied) -> None:
    """The Candidate's `best` checkpoint stays; the Study holds no other folder."""
    result = studied.result
    trial = studied.client.get_run(result.candidate_run_id)
    study_folder = studied.store.checkpoints / result.study_run_id

    assert result.candidate_checkpoint.is_file()
    assert result.candidate_checkpoint.name == "best.ckpt"
    assert result.candidate_checkpoint.parent == pathlib.Path(
        trial.data.tags["checkpoint_dir"]
    )
    assert list(study_folder.iterdir()) == [result.candidate_checkpoint.parent]
    assert trial.data.tags["checkpoints"] == "kept"
