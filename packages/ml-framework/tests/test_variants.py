"""Dataset Variants: drafted, finalized into a temporary Project store, loaded."""

import json
import pathlib
import stat
from fractions import Fraction

import pandas as pd
import pytest
import torch
from mlflow import MlflowClient

from ml_framework.item_store import MissingItemError, store_item
from ml_framework.manifest import manifest_hash
from ml_framework.profile import (
    ProfilePolicy,
    SetName,
    SplitStrategy,
    StrategyFallback,
    Unit,
)
from ml_framework.project_store import ProjectStore
from ml_framework.splits import LeakingSplitError
from ml_framework.testing import write_noise_images
from ml_framework.variants import (
    DatasetVariant,
    FinalizedVariantError,
    VariantStoreError,
    draft_variant,
    load_variant,
)

SEVENTY_TEN_TWENTY = SplitStrategy(
    name="70/10/20",
    shares={
        SetName.TRAINING: Fraction(7, 10),
        SetName.VALIDATION: Fraction(1, 10),
        SetName.TEST: Fraction(2, 10),
    },
)
SIXTY_TWENTY_TWENTY = SplitStrategy(
    name="60/20/20",
    shares={
        SetName.TRAINING: Fraction(6, 10),
        SetName.VALIDATION: Fraction(2, 10),
        SetName.TEST: Fraction(2, 10),
    },
)
POLICY = ProfilePolicy(
    split_strategies=(SEVENTY_TEN_TWENTY, SIXTY_TWENTY_TWENTY),
    min_examples_per_set=1,
    fallback=StrategyFallback(preferred="70/10/20", fallback="60/20/20"),
)
GROUPS, ITEMS_PER_GROUP = 20, 3
READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH


@pytest.fixture
def item_store(tmp_path: pathlib.Path) -> pathlib.Path:
    """Return the root of an empty Item Store."""
    return tmp_path / "item-store"


@pytest.fixture
def source_manifest(tmp_path: pathlib.Path, item_store: pathlib.Path) -> pd.DataFrame:
    """Twenty Groups of three noise images; even Groups are label a.

    Each Group's first Item is in Wave `late`, the rest in Wave `early`.
    """
    relative = [
        f"g{g:02d}/{i}.jpg" for g in range(GROUPS) for i in range(ITEMS_PER_GROUP)
    ]
    paths = write_noise_images(tmp_path / "received", relative)
    return pd.DataFrame(
        [
            {
                "file_hash": store_item(path, item_store),
                "label": "a" if int(path.parent.name[1:]) % 2 == 0 else "b",
                "group": path.parent.name,
                "wave": "late" if path.stem == "0" else "early",
            }
            for path in paths
        ]
    )


@pytest.fixture
def store(tmp_path: pathlib.Path) -> ProjectStore:
    """Return an empty Project store."""
    return ProjectStore(tmp_path / "projects" / "demo")


def _draft(source_manifest: pd.DataFrame, **overrides: object) -> DatasetVariant:
    arguments: dict = {
        "name": "grouped",
        "unit": Unit.ITEM,
        "strategy": SEVENTY_TEN_TWENTY,
        "seed": 0,
        "policy": POLICY,
    }
    return draft_variant(source_manifest, **(arguments | overrides))


def test_a_draft_carries_its_split_and_profile_flags(
    source_manifest: pd.DataFrame,
) -> None:
    """The flags shown before finalizing, judged under the policy."""
    variant = _draft(source_manifest)

    assert not variant.finalized
    assert set(variant.manifest["set"]) == {"training", "validation", "test"}
    assert variant.flags == {
        "leaking": False,
        "imbalanced": False,
        "needs_fallback_strategy": False,
        "viable/70/10/20": True,
        "viable/60/20/20": True,
    }


def test_a_leaking_holdout_is_refused_unless_allowed(
    source_manifest: pd.DataFrame,
) -> None:
    """The request to allow leaking is stored with the variant."""
    with pytest.raises(LeakingSplitError):
        _draft(source_manifest, holdout=["late"])

    variant = _draft(source_manifest, holdout=["late"], allow_leaking=True)

    assert variant.flags["leaking"] is True
    assert variant.spec.allow_leaking is True


def test_a_draft_can_be_changed(source_manifest: pd.DataFrame) -> None:
    """Changing a draft redraws its Split and recomputes its profile."""
    variant = _draft(source_manifest)

    variant.change(strategy=SIXTY_TWENTY_TWENTY, seed=3)

    assert variant.spec.strategy == SIXTY_TWENTY_TWENTY
    assert (
        variant.profile
        == _draft(source_manifest, strategy=SIXTY_TWENTY_TWENTY, seed=3).profile
    )


def test_finalizing_logs_one_dataset_run(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """Tags, params, metrics, artifacts and the dataset input of the run."""
    variant = _draft(source_manifest, holdout=["late"], allow_leaking=True)

    run_id = variant.finalize(store, item_store)

    client = MlflowClient(tracking_uri=store.tracking_uri)
    run = client.get_run(run_id)
    experiment = client.get_experiment(run.info.experiment_id)
    assert experiment.name == "datasets"
    assert run.info.run_name == "grouped"
    assert run.info.status == "FINISHED"
    tags = run.data.tags
    assert tags["run_type"] == "dataset"
    assert tags["manifest_hash"] == variant.manifest_hash
    assert tags["unit"] == "item"
    assert tags["leaking"] == "true"
    assert tags["imbalanced"] == "false"
    assert tags["viable/70/10/20"] == "true"
    assert run.data.params["split_strategy"] == "70/10/20"
    assert run.data.params["holdout"] == "late"
    assert run.data.params["allow_leaking"] == "true"
    assert run.data.params["seed"] == "0"
    metrics = run.data.metrics
    assert metrics["items"] == GROUPS * ITEMS_PER_GROUP
    assert metrics["groups"] == GROUPS
    assert metrics["leaking_groups"] == GROUPS
    assert metrics["examples/test/a"] == GROUPS / 2
    assert metrics["class_balance/a"] == pytest.approx(0.5)
    artifacts = {a.path for a in client.list_artifacts(run_id)}
    assert artifacts == {"manifest.csv", "profile.json", "variant.json"}
    (dataset_input,) = run.inputs.dataset_inputs
    assert dataset_input.dataset.name == "grouped"
    assert dataset_input.dataset.digest == variant.manifest_hash[:36]
    assert {t.key: t.value for t in dataset_input.tags} == {
        "mlflow.data.context": "finalized"
    }


def test_finalizing_writes_the_manifest_read_only_under_its_hash(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """The Project store keeps the Manifest beside MLflow, read-only."""
    variant = _draft(source_manifest)

    variant.finalize(store, item_store)

    path = store.variants / f"{variant.manifest_hash}.csv"
    assert variant.manifest_path == path
    assert stat.S_IMODE(path.stat().st_mode) == READ_ONLY
    assert manifest_hash(pd.read_csv(path)) == variant.manifest_hash


def test_a_finalized_variant_cannot_be_changed(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """Neither its spec, its attributes nor its Manifest can be changed."""
    variant = _draft(source_manifest)
    variant.finalize(store, item_store)
    before = variant.manifest

    with pytest.raises(FinalizedVariantError):
        variant.change(seed=1)
    with pytest.raises(FinalizedVariantError):
        variant._spec = variant.spec  # noqa: SLF001
    with pytest.raises(FinalizedVariantError):
        variant.finalize(store, item_store)
    copy = variant.manifest
    copy.loc[0, "set"] = "test"

    pd.testing.assert_frame_equal(variant.manifest, before)


def test_changes_to_a_finalized_variant_make_a_new_draft(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """`derive` gives a new draft, finalized as a new run."""
    variant = _draft(source_manifest)
    run_id = variant.finalize(store, item_store)

    derived = variant.derive(name="reseeded", seed=1)

    assert not derived.finalized
    assert derived.manifest_hash != variant.manifest_hash
    assert derived.finalize(store, item_store) != run_id


def test_finalizing_the_same_manifest_and_unit_again_reuses_its_run(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """Identity is the Manifest hash and the Unit."""
    run_id = _draft(source_manifest).finalize(store, item_store)

    assert _draft(source_manifest).finalize(store, item_store) == run_id
    assert _draft(source_manifest, unit=Unit.GROUP).finalize(store, item_store) != (
        run_id
    )


def test_finalizing_refuses_items_missing_from_the_item_store(
    source_manifest: pd.DataFrame, store: ProjectStore, tmp_path: pathlib.Path
) -> None:
    """A variant whose Items can't be served is never finalized."""
    variant = _draft(source_manifest)

    with pytest.raises(MissingItemError):
        variant.finalize(store, tmp_path / "empty-store")
    assert not variant.finalized


def test_a_finalized_variant_loads_back_from_its_run(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """A Trial's `dataset_run_id` is enough to get the variant back."""
    variant = _draft(source_manifest, holdout=["late"], allow_leaking=True)
    run_id = variant.finalize(store, item_store)

    loaded = load_variant(store, run_id)

    assert loaded.finalized
    assert loaded.run_id == run_id
    assert loaded.spec == variant.spec
    assert loaded.profile == variant.profile
    assert loaded.manifest_hash == variant.manifest_hash


def test_loading_refuses_an_altered_manifest(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """A Manifest edited on disk no longer matches its run."""
    variant = _draft(source_manifest)
    run_id = variant.finalize(store, item_store)
    path = store.variants / f"{variant.manifest_hash}.csv"
    path.chmod(0o600)
    path.write_text(path.read_text().replace(",training", ",test", 1))

    with pytest.raises(VariantStoreError, match="no longer hashes"):
        load_variant(store, run_id)


def test_a_finalized_variant_serves_each_set_from_the_item_store(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """Twenty `late` Items in the Test set, labels indexed by `classes`."""
    variant = _draft(source_manifest, holdout=["late"], allow_leaking=True)
    variant.finalize(store, item_store)

    test = variant.torch_dataset(
        SetName.TEST,
        item_store_root=item_store,
        pipeline=lambda path: torch.tensor([path.stat().st_size]),
        classes=["a", "b"],
    )

    assert len(test) == GROUPS
    assert all(path.is_relative_to(item_store) for path in test.image_paths)
    assert sorted(test.labels) == [0] * (GROUPS // 2) + [1] * (GROUPS // 2)
    image, label = test[0]
    assert image.item() == test.image_paths[0].stat().st_size
    assert label.dtype == torch.long


def test_a_draft_does_not_feed_an_experiment(source_manifest: pd.DataFrame) -> None:
    """Only finalized variants feed an Experiment."""
    with pytest.raises(FinalizedVariantError):
        _draft(source_manifest).torch_dataset(
            SetName.TRAINING,
            item_store_root=pathlib.Path(),
            pipeline=torch.tensor,
            classes=["a", "b"],
        )


def test_a_group_unit_variant_is_not_loaded_yet(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """Loading whole Groups as examples is left for later."""
    variant = _draft(source_manifest, unit=Unit.GROUP)
    variant.finalize(store, item_store)

    with pytest.raises(NotImplementedError):
        variant.torch_dataset(
            SetName.TRAINING,
            item_store_root=item_store,
            pipeline=torch.tensor,
            classes=["a", "b"],
        )


def test_the_spec_artifact_records_the_split_strategy(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """The person's chosen Split Strategy is kept with the run."""
    variant = _draft(source_manifest)
    run_id = variant.finalize(store, item_store)

    local = MlflowClient(tracking_uri=store.tracking_uri).download_artifacts(
        run_id, "variant.json", str(store.root)
    )

    written = json.loads(pathlib.Path(local).read_text())
    assert written["strategy"]["name"] == "70/10/20"
    assert written["holdout"] is None
