"""Dataset Variants: drafted, finalized into a temporary Project store, loaded."""

import json
import pathlib
import stat
import warnings
from fractions import Fraction

import pandas as pd
import pytest
import torch
from mlflow import MlflowClient
from mlflow.data.dataset_source_registry import get_dataset_source_from_json
from pydantic import ValidationError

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
    UnviableStrategyError,
    VariantSpec,
    VariantStoreError,
    load_variant,
    viable_flag,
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
# With a Holdout as the Test set, 70/10/20's Training:Validation.
SEVENTY_TEN = SplitStrategy(
    name="70:10",
    shares={SetName.TRAINING: Fraction(7, 8), SetName.VALIDATION: Fraction(1, 8)},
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


def _draft(
    source_manifest: pd.DataFrame,
    *,
    policy: ProfilePolicy = POLICY,
    **overrides: object,
) -> DatasetVariant:
    """Draft a 70/10/20 Item-unit variant, with `overrides` to its spec.

    With a Holdout, the Strategy is 70:10 of the remaining Waves.
    """
    holdout = overrides.get("holdout") is not None
    spec: dict = {
        "name": "grouped",
        "unit": Unit.ITEM,
        "strategy": SEVENTY_TEN if holdout else SEVENTY_TEN_TWENTY,
        "seed": 0,
    }
    return DatasetVariant(
        source_manifest, VariantSpec(**(spec | overrides)), policy=policy
    )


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
        "allow_unviable_strategy": False,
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
    assert tags["recommended_split"] == "70:10"  # its Holdout is the Test set
    assert tags["recommended_k"] == "8"
    assert run.data.params["split_strategy"] == "70:10"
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


def test_the_dataset_input_declares_its_source_and_schema(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """MLflow is told the source and schema, so it warns about neither."""
    source_manifest = source_manifest.assign(frame_index=range(len(source_manifest)))
    variant = _draft(source_manifest)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_id = variant.finalize(store, item_store)

    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert not [m for m in messages if "dataset source" in m or "schema" in m]
    run = MlflowClient(tracking_uri=store.tracking_uri).get_run(run_id)
    (dataset_input,) = run.inputs.dataset_inputs
    dataset = dataset_input.dataset
    source = get_dataset_source_from_json(dataset.source, dataset.source_type)
    assert source.uri == str(variant.manifest_path.resolve())
    columns = json.loads(dataset.schema)["mlflow_colspec"]
    assert {c["name"]: c["type"] for c in columns}["frame_index"] == "long"


def test_a_loaded_variant_has_the_flags_its_run_was_tagged_with(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """Logging and loading name the flags with the same keys."""
    variant = _draft(source_manifest, holdout=["late"], allow_leaking=True)
    run_id = variant.finalize(store, item_store)

    loaded = load_variant(store, run_id)

    tags = MlflowClient(tracking_uri=store.tracking_uri).get_run(run_id).data.tags
    assert viable_flag(SEVENTY_TEN_TWENTY) in loaded.flags
    assert {key: tags[key] for key in loaded.flags} == {
        key: str(value).lower() for key, value in loaded.flags.items()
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


def test_finalizing_the_same_variant_again_reuses_its_run(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """Same Manifest and spec: the same run. Another Unit is another variant."""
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


def _paths(dataset: object) -> set[pathlib.Path]:
    return set(dataset.image_paths)  # type: ignore[attr-defined]


@pytest.mark.parametrize("k", [2, 3, 5])
def test_folds_divide_the_non_test_records_and_never_touch_the_test_set(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path, k: int
) -> None:
    """Each fold's Validation set is one fold; its Training set, the rest.

    The k Validation sets together are exactly the Training and Validation
    sets, and no fold holds a Test set Item or shares a Group across its sets.
    """
    variant = _draft(source_manifest)
    variant.finalize(store, item_store)

    folds = variant.folds(k)

    def dataset(set_name: SetName, **fold: int) -> object:
        if fold:
            return variant.fold_dataset(
                set_name,
                folds=folds,
                **fold,
                item_store_root=item_store,
                pipeline=torch.tensor,
                classes=["a", "b"],
            )
        return variant.torch_dataset(
            set_name,
            item_store_root=item_store,
            pipeline=torch.tensor,
            classes=["a", "b"],
        )

    test = _paths(dataset(SetName.TEST))
    non_test = _paths(dataset(SetName.TRAINING)) | _paths(dataset(SetName.VALIDATION))
    hash_group = dict(
        zip(variant.manifest["file_hash"], variant.manifest["group"], strict=True)
    )
    validations = []
    for fold in range(k):
        training = _paths(dataset(SetName.TRAINING, fold=fold))
        validation = _paths(dataset(SetName.VALIDATION, fold=fold))
        assert training | validation == non_test
        assert not training & validation
        assert not (training | validation) & test
        groups = {hash_group[p.stem] for p in training}
        assert not groups & {hash_group[p.stem] for p in validation}
        validations.append(validation)
    assert set().union(*validations) == non_test
    assert sum(len(v) for v in validations) == len(non_test)
    assert variant.folds(k).index.equals(
        variant.manifest.index[variant.manifest["set"] != "test"]
    )


def test_a_fold_has_no_test_set_and_is_one_of_k(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """The Test set is the variant's own; a fold number must be 0 to k-1."""
    variant = _draft(source_manifest)
    variant.finalize(store, item_store)
    common = {
        "item_store_root": item_store,
        "pipeline": torch.tensor,
        "classes": ["a", "b"],
    }

    folds = variant.folds(2)

    with pytest.raises(ValueError, match="no Test set"):
        variant.fold_dataset(SetName.TEST, folds=folds, fold=0, **common)
    with pytest.raises(ValueError, match="not one of the 2 folds"):
        variant.fold_dataset(SetName.TRAINING, folds=folds, fold=2, **common)
    with pytest.raises(ValueError, match="draw them with folds"):
        variant.fold_dataset(SetName.TRAINING, folds=folds[1:], fold=0, **common)


def test_folds_are_seeded_by_the_variant_unless_another_seed_is_given(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """The variant's seed by default; an explicit seed draws other folds."""
    variant = _draft(source_manifest)
    variant.finalize(store, item_store)

    assert variant.folds(4).equals(variant.folds(4, seed=variant.spec.seed))
    assert not variant.folds(4).equals(variant.folds(4, seed=1))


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
    """The person's chosen Split Strategy and the policy are kept with the run."""
    variant = _draft(source_manifest)
    run_id = variant.finalize(store, item_store)

    local = MlflowClient(tracking_uri=store.tracking_uri).download_artifacts(
        run_id, "variant.json", str(store.root)
    )

    written = json.loads(pathlib.Path(local).read_text())
    assert written["spec"]["strategy"]["name"] == "70/10/20"
    assert written["spec"]["holdout"] is None
    assert written["policy"]["min_examples_per_set"] == POLICY.min_examples_per_set


def test_an_unviable_strategy_is_refused_unless_allowed(
    source_manifest: pd.DataFrame,
) -> None:
    """Twenty Groups can't give every label 100 examples in every set."""
    strict = POLICY.model_copy(update={"min_examples_per_set": 100})
    with pytest.raises(UnviableStrategyError, match="70/10/20"):
        _draft(source_manifest, policy=strict)

    variant = _draft(source_manifest, policy=strict, allow_unviable_strategy=True)

    assert variant.flags["viable/70/10/20"] is False
    assert variant.flags["allow_unviable_strategy"] is True


def test_a_refused_change_leaves_the_draft_as_it_was(
    source_manifest: pd.DataFrame,
) -> None:
    """A redraw that is refused doesn't half-change the draft."""
    variant = _draft(source_manifest)
    before = variant.manifest

    with pytest.raises(LeakingSplitError):
        variant.change(holdout=["late"], strategy=SEVENTY_TEN)

    pd.testing.assert_frame_equal(variant.manifest, before)
    assert variant.spec.holdout is None


def test_the_unviable_strategy_override_is_logged(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """As a param and, with the other flags, as a tag."""
    strict = POLICY.model_copy(update={"min_examples_per_set": 100})
    variant = _draft(source_manifest, policy=strict, allow_unviable_strategy=True)

    run = MlflowClient(tracking_uri=store.tracking_uri).get_run(
        variant.finalize(store, item_store)
    )

    assert run.data.params["allow_unviable_strategy"] == "true"
    assert run.data.tags["allow_unviable_strategy"] == "true"
    assert run.data.tags["viable/70/10/20"] == "false"


def test_the_digest_is_the_manifest_hash_cut_for_mlflow(
    source_manifest: pd.DataFrame,
) -> None:
    """MLflow's dataset digest holds at most 36 characters."""
    variant = _draft(source_manifest)

    assert variant.digest == variant.manifest_hash[:36]


@pytest.mark.parametrize(
    "change",
    [
        {"name": "renamed"},
        {"allow_leaking": True},
        {"allow_unviable_strategy": True},
    ],
)
def test_a_different_spec_on_the_same_manifest_gets_its_own_run(
    source_manifest: pd.DataFrame,
    store: ProjectStore,
    item_store: pathlib.Path,
    change: dict,
) -> None:
    """Identity is the Manifest hash and the variant hash, not the Manifest alone."""
    variant = _draft(source_manifest)
    run_id = variant.finalize(store, item_store)
    other = variant.derive(**change)

    assert other.manifest_hash == variant.manifest_hash
    assert other.finalize(store, item_store) != run_id


def test_a_different_policy_on_the_same_manifest_gets_its_own_run(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """The policy decides the flags, so it is part of the variant."""
    run_id = _draft(source_manifest).finalize(store, item_store)
    looser = POLICY.model_copy(update={"imbalance_tolerance": 0.5})

    assert _draft(source_manifest, policy=looser).finalize(store, item_store) != run_id


def test_loading_refuses_a_run_that_did_not_finish(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """A run marked FAILED was never a finalized variant."""
    run_id = _draft(source_manifest).finalize(store, item_store)
    MlflowClient(tracking_uri=store.tracking_uri).set_terminated(run_id, "FAILED")

    with pytest.raises(VariantStoreError, match="FAILED"):
        load_variant(store, run_id)


def test_a_finalized_variants_profile_and_spec_cannot_be_edited_in_place(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """The profile's and spec's dicts are handed out as copies."""
    variant = _draft(source_manifest)
    variant.finalize(store, item_store)

    variant.profile.class_balance["a"] = 1.0
    variant.spec.strategy.shares[SetName.TEST] = Fraction(1)

    assert variant.profile.class_balance["a"] == pytest.approx(0.5)
    assert variant.spec.strategy.shares[SetName.TEST] == Fraction(1, 5)


@pytest.mark.parametrize(
    ("strategy", "holdout", "problem"),
    [
        (SEVENTY_TEN, None, "'70:10' has no Test share and no Holdout is named"),
        (
            SEVENTY_TEN_TWENTY,
            ("late",),
            r"'70/10/20' has a Test share of 1/5, but the Holdout \['late'\]",
        ),
        (SEVENTY_TEN, (), "A Holdout must name at least one Wave"),
        (
            SplitStrategy(
                name="lopsided",
                shares={
                    SetName.VALIDATION: Fraction(1, 2),
                    SetName.TEST: Fraction(1, 2),
                },
            ),
            None,
            "'lopsided' has no Training share",
        ),
    ],
)
def test_a_split_needs_training_and_exactly_one_test_set(
    strategy: SplitStrategy, holdout: tuple[str, ...] | None, problem: str
) -> None:
    """A Test share or a Holdout, never neither or both, so nothing is ignored."""
    with pytest.raises(ValidationError, match=problem):
        VariantSpec(
            name="bad", unit=Unit.ITEM, strategy=strategy, seed=0, holdout=holdout
        )


def test_a_holdout_variant_shares_the_remaining_waves_and_is_advised_70_10(
    source_manifest: pd.DataFrame,
) -> None:
    """The Holdout is the Test set; 7/8 and 1/8 of the rest; k from 7:1 alone."""
    variant = _draft(source_manifest, holdout=["late"], allow_leaking=True)

    manifest = variant.manifest
    assert ((manifest["set"] == "test") == (manifest["wave"] == "late")).all()
    assert variant.recommendation == {
        "recommended_split": "70:10",
        "recommended_k": "8",
    }


def test_a_variant_finalized_under_older_rules_still_loads(
    source_manifest: pd.DataFrame, store: ProjectStore, item_store: pathlib.Path
) -> None:
    """A 70/10/20 Strategy with a Holdout, as finalized before the rule, reads back."""
    old = VariantSpec.from_store(
        {
            "name": "old-holdout",
            "unit": "item",
            "strategy": SEVENTY_TEN_TWENTY.model_dump(),
            "seed": 0,
            "holdout": ["late"],
            "allow_leaking": True,
        }
    )
    run_id = DatasetVariant(source_manifest, old, policy=POLICY).finalize(
        store, item_store
    )

    assert load_variant(store, run_id).spec == old
