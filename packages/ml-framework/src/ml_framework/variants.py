"""Dataset Variants: drafted from a Source Dataset, finalized, logged to MLflow.

A draft is a Source Dataset's Manifest, a Unit and a Split drawn by an
explicitly chosen Split Strategy (ADR 0006), with its Dataset Profile computed.
It can be changed until it is finalized. Finalizing locks it, writes its
Manifest read-only to the Project store, and logs it to that store's MLflow
experiment `datasets` as one run tagged `run_type=dataset` (ADR 0001, ADR
0003). A finalized variant can't be changed; `derive` makes a new draft.

Only a finalized variant feeds an Experiment: it serves each set of its Split
as a torch Dataset reading Items from the Project's Item Store.
"""

import hashlib
import json
import pathlib
import tempfile
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Self

import mlflow.artifacts
import mlflow.data
import numpy as np
import pandas as pd
import torch
from mlflow import MlflowClient
from mlflow.entities import Dataset, DatasetInput, InputTag
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ml_framework.datasets import LazyImageDataset
from ml_framework.item_store import find_item, write_durably
from ml_framework.manifest import effective_groups, manifest_hash
from ml_framework.profile import (
    DatasetProfile,
    ProfilePolicy,
    SetName,
    SplitStrategy,
    Unit,
    profile_dataset,
)
from ml_framework.project_store import ProjectStore
from ml_framework.splits import draw_folds, draw_split
from ml_framework.tracking import terminating
from ml_framework.validation_plan import recommendation, split_problems

DATASETS_EXPERIMENT = "datasets"
RUN_TYPE = "dataset"
# MLflow's dataset digest holds at most 36 characters (see
# docs/research/mlflow-dataset-tracking.md, 1.2).
DIGEST_LENGTH = 36
MANIFEST_ARTIFACT = "manifest.csv"
PROFILE_ARTIFACT = "profile.json"
SPEC_ARTIFACT = "variant.json"
# Validation context marking a spec read back from a store (`VariantSpec.from_store`).
_STORED = "stored"


FINALIZED_MESSAGE = "A finalized Dataset Variant can't be changed; derive a new one"


class FinalizedVariantError(RuntimeError):
    """A finalized Dataset Variant was changed, or a draft was used as final."""


class UnviableStrategyError(ValueError):
    """The Dataset Profile marks the Split Strategy not viable, with no override."""


class VariantStoreError(RuntimeError):
    """The Project store disagrees with a variant: a missing or altered Manifest."""


class VariantSpec(BaseModel):
    """How a Dataset Variant is drawn from its Source Dataset, chosen by a person.

    The Test set is either `strategy`'s Test share, drawn by Group, or
    `holdout`, the Waves that form it; then `strategy` gives only Training and
    Validation shares of the remaining Waves. Neither, both, or no Training
    share is refused (`split_problems`), except for a spec read back from a
    store (`from_store`), so a variant finalized before that rule still loads.

    `allow_leaking` is the Project's explicit request to build a Split that
    puts a Group in more than one set. `allow_unviable_strategy` is its
    explicit request to use a Split Strategy the Dataset Profile marks not
    viable (too few examples of some label in some set). Both are stored and
    logged with the variant.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    unit: Unit
    strategy: SplitStrategy
    seed: int
    holdout: tuple[str, ...] | None = None
    allow_leaking: bool = False
    allow_unviable_strategy: bool = False

    @field_validator("holdout", mode="before")
    @classmethod
    def _sorted_holdout(cls, holdout: object) -> object:
        """Keep a Holdout's Waves sorted, so the same Waves make the same spec."""
        if holdout is None or isinstance(holdout, str):
            return holdout
        return tuple(sorted(holdout))  # type: ignore[arg-type]

    @model_validator(mode="after")
    def _one_test_set(self, info: ValidationInfo) -> Self:
        """Refuse a Split with no Training share, or not exactly one Test set."""
        if info.context and info.context.get(_STORED):
            return self
        problems = split_problems(self.strategy, self.holdout)
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @classmethod
    def from_store(cls, data: Mapping[str, Any]) -> Self:
        """Read back a stored spec as it was finalized, under the rules of its day."""
        return cls.model_validate(data, context={_STORED: True})


class DatasetVariant:
    """A Dataset Variant: a draft until `finalize`, then immutable."""

    _finalized: bool = False

    def __init__(
        self,
        source_manifest: pd.DataFrame,
        spec: VariantSpec,
        *,
        policy: ProfilePolicy | None = None,
        embeddings: np.ndarray | None = None,
    ) -> None:
        """Draft a variant: draw its Split and compute its Dataset Profile.

        `source_manifest` is the Source Dataset's Manifest (any `set` column is
        replaced by the Split). `policy` and `embeddings` are passed to
        `profile_dataset`. Raise `LeakingSplitError` for a leaking Split that
        `spec` doesn't allow.
        """
        self._source = source_manifest.drop(columns="set", errors="ignore").copy()
        self._policy = policy
        self._embeddings = embeddings
        self._run_id: str | None = None
        self._manifest_path: pathlib.Path | None = None
        self._draw(spec)

    def _draw(self, spec: VariantSpec) -> None:
        """Draw the Split and profile it; on any refusal, change nothing."""
        manifest = draw_split(
            self._source,
            strategy=spec.strategy,
            seed=spec.seed,
            holdout=spec.holdout,
            allow_leaking=spec.allow_leaking,
        )
        profile = profile_dataset(
            manifest, unit=spec.unit, policy=self._policy, embeddings=self._embeddings
        )
        viability = profile.split_viability.get(spec.strategy.name)
        unviable = viability is not None and not viability.viable
        if unviable and not spec.allow_unviable_strategy:
            msg = (
                f"The Dataset Profile marks {spec.strategy.name!r} not viable "
                f"in the {spec.unit} unit; allow an unviable Split Strategy "
                "to use it anyway"
            )
            raise UnviableStrategyError(msg)
        self._spec = spec
        self._manifest = manifest
        self._profile = profile

    def _respec(self, changes: dict[str, Any]) -> VariantSpec:
        """Return this variant's spec with `changes`, validated afresh."""
        return VariantSpec.model_validate({**self._spec.model_dump(), **changes})

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse every change once finalized."""
        if self._finalized:
            raise FinalizedVariantError(FINALIZED_MESSAGE)
        super().__setattr__(name, value)

    @property
    def spec(self) -> VariantSpec:
        """Return a copy of how this variant was drawn."""
        return self._spec.model_copy(deep=True)

    @property
    def manifest(self) -> pd.DataFrame:
        """Return a copy of the Manifest, with its Split in the `set` column."""
        return self._manifest.copy()

    @property
    def manifest_hash(self) -> str:
        """Return the Manifest's hash: with `variant_hash`, the variant's identity."""
        return manifest_hash(self._manifest)

    @property
    def digest(self) -> str:
        """Return the Manifest hash cut to MLflow's dataset digest length.

        The digest `log_input` records for this variant, here and on every
        Study and Trial run that uses it.
        """
        return self.manifest_hash[:DIGEST_LENGTH]

    @property
    def variant_hash(self) -> str:
        """Return the sha256 of the variant's spec and profile policy, as logged.

        Two variants with the same Manifest but a different name, Holdout,
        override or policy have different hashes, so each gets its own run.
        """
        canonical = json.dumps(self._description(), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _description(self) -> dict[str, object]:
        """Return the spec and profile policy, as written to `variant.json`."""
        return {
            "spec": self._spec.model_dump(mode="json"),
            "policy": self._profile.policy.model_dump(mode="json"),
        }

    @property
    def profile(self) -> DatasetProfile:
        """Return a copy of the Dataset Profile, counted in the variant's Unit."""
        return self._profile.model_copy(deep=True)

    @property
    def flags(self) -> dict[str, bool]:
        """Return the Dataset Profile's flags, as logged to MLflow as tags.

        `leaking` and `imbalanced` always; `needs_fallback_strategy` when the
        policy names a fallback; `viable/<Split Strategy>` for each judged one;
        and `allow_unviable_strategy`, the Project's override of viability.
        """
        flags = {
            "leaking": self._profile.leaking,
            "imbalanced": self._profile.imbalanced,
        }
        if self._profile.needs_fallback_strategy is not None:
            flags["needs_fallback_strategy"] = self._profile.needs_fallback_strategy
        flags.update(
            {
                f"viable/{name}": viability.viable
                for name, viability in self._profile.split_viability.items()
            }
        )
        flags["allow_unviable_strategy"] = self._spec.allow_unviable_strategy
        return flags

    @property
    def recommendation(self) -> dict[str, str]:
        """Return the recommended Split Strategy, as advice.

        Logged to MLflow as tags; nothing enforces it (`validation_plan`). No
        cross-validation `k` is recommended (ADR 0007).
        """
        return recommendation(self._spec.strategy, self._spec.holdout)

    @property
    def finalized(self) -> bool:
        """Return whether the variant is locked and logged."""
        return self._finalized

    @property
    def run_id(self) -> str | None:
        """Return the MLflow run the variant was finalized as, or None if a draft."""
        return self._run_id

    @property
    def manifest_path(self) -> pathlib.Path | None:
        """Return the read-only Manifest in the Project store, or None if a draft."""
        return self._manifest_path

    def change(self, **changes: Any) -> None:  # noqa: ANN401
        """Change a draft's `VariantSpec` fields and redraw its Split and profile.

        Raise `FinalizedVariantError` if the variant is finalized: `derive`
        makes a new variant instead.
        """
        if self._finalized:
            raise FinalizedVariantError(FINALIZED_MESSAGE)
        self._draw(self._respec(changes))

    def derive(self, **changes: Any) -> "DatasetVariant":  # noqa: ANN401
        """Return a new draft of the same Source Dataset, with `changes` to the spec."""
        return DatasetVariant(
            self._source,
            self._respec(changes),
            policy=self._policy,
            embeddings=self._embeddings,
        )

    def finalize(self, store: ProjectStore, item_store_root: pathlib.Path) -> str:
        """Lock the variant, store its Manifest and log it to MLflow; return the run ID.

        Every Item must be in the Item Store at `item_store_root`. The Manifest
        is written read-only to `store.variants` as `<manifest hash>.csv`. If
        this store already holds a finalized run with the same Manifest hash
        and `variant_hash`, it isn't logged again: its run ID is returned.
        """
        if self._finalized:
            msg = f"Already finalized as run {self._run_id}"
            raise FinalizedVariantError(msg)
        for file_hash in self._manifest["file_hash"]:
            find_item(item_store_root, file_hash)
        digest = self.manifest_hash
        manifest_path = _store_manifest(self._manifest, store.variants, digest)
        client = MlflowClient(tracking_uri=store.tracking_uri)
        experiment_id = store.experiment_id(client, DATASETS_EXPERIMENT)
        run_id = _existing_run(client, experiment_id, digest, self.variant_hash)
        if run_id is None:
            run_id = self._log(client, experiment_id, manifest_path, digest)
        self._run_id = run_id
        self._manifest_path = manifest_path
        self._finalized = True
        return run_id

    def _log(
        self,
        client: MlflowClient,
        experiment_id: str,
        manifest_path: pathlib.Path,
        digest: str,
    ) -> str:
        """Log the variant as one `run_type=dataset` run and return its ID."""
        run = client.create_run(
            experiment_id,
            run_name=self._spec.name,
            tags={
                "run_type": RUN_TYPE,
                "manifest_hash": digest,
                "variant_hash": self.variant_hash,
                "unit": str(self._spec.unit),
                **{key: str(value).lower() for key, value in self.flags.items()},
                **self.recommendation,
            },
        )
        run_id = run.info.run_id
        with terminating(client, run_id):
            for key, value in _params(self._spec, digest).items():
                client.log_param(run_id, key, value)
            for key, value in _metrics(self._manifest, self._profile).items():
                client.log_metric(run_id, key, value)
            with tempfile.TemporaryDirectory() as folder:
                copy = pathlib.Path(folder) / MANIFEST_ARTIFACT
                copy.write_bytes(manifest_path.read_bytes())
                client.log_artifact(run_id, str(copy))
            client.log_dict(
                run_id, self._profile.model_dump(mode="json"), PROFILE_ARTIFACT
            )
            client.log_dict(run_id, self._description(), SPEC_ARTIFACT)
            client.log_inputs(
                run_id, datasets=[self._dataset_input(manifest_path, "finalized")]
            )
        return run_id

    def dataset_input(self, context: str) -> DatasetInput:
        """Return this finalized variant as an MLflow dataset input for a run.

        Its digest is `digest`, the Manifest hash, so `datasets.digest` finds
        every run that used this exact Manifest; `context` says how the run
        used it, such as `finalized` or `experiment`.
        """
        if not self._finalized or self._manifest_path is None:
            msg = "Only a finalized Dataset Variant is logged as a run's input"
            raise FinalizedVariantError(msg)
        return self._dataset_input(self._manifest_path, context)

    def _dataset_input(self, manifest_path: pathlib.Path, context: str) -> DatasetInput:
        dataset = mlflow.data.from_pandas(
            self._manifest,
            source=str(manifest_path.resolve()),
            name=self._spec.name,
            digest=self.digest,
        )
        return DatasetInput(
            Dataset(**dataset.to_dict()),
            tags=[InputTag("mlflow.data.context", context)],
        )

    def torch_dataset(
        self,
        set_name: SetName,
        *,
        item_store_root: pathlib.Path,
        pipeline: Callable[[pathlib.Path], torch.Tensor],
        classes: Sequence[str],
    ) -> LazyImageDataset:
        """Return one set of the Split as a torch Dataset over the Item Store.

        Each example is one Item, run through `pipeline` (a BuiltPipeline's
        `training` or `evaluation`); its label is its index in `classes`.
        Raise `FinalizedVariantError` for a draft, and `NotImplementedError`
        for a Group-unit variant, which isn't loaded yet.
        """
        in_set = self._manifest["set"] == SetName(set_name).value
        return self._torch_dataset(
            in_set.to_numpy(),
            item_store_root=item_store_root,
            pipeline=pipeline,
            classes=classes,
        )

    def folds(self, k: int, *, seed: int | None = None) -> pd.Series:
        """Return the cross-validation fold of each non-Test Record, 0 to k-1.

        Not offered for training a neural network (ADR 0007); kept for a
        classical model.

        The Training and Validation sets are pooled and divided into `k` folds
        by `draw_folds`, seeded with `seed`, or the variant's own seed if None,
        so the same variant, `k` and seed always give the same folds. The Test
        set is in none of them. Raise `SplitError` if the non-Test Records
        hold fewer than `k` Groups.
        """
        manifest = self._manifest
        return draw_folds(
            manifest[manifest["set"] != SetName.TEST.value],
            k=k,
            seed=self._spec.seed if seed is None else seed,
        )

    def fold_dataset(  # noqa: PLR0913 - a fold, a set, and torch_dataset's own
        self,
        set_name: SetName,
        *,
        folds: pd.Series,
        fold: int,
        item_store_root: pathlib.Path,
        pipeline: Callable[[pathlib.Path], torch.Tensor],
        classes: Sequence[str],
    ) -> LazyImageDataset:
        """Return one set of fold `fold` of `folds`, as `torch_dataset` would.

        `folds` is what `folds` returned, drawn once and passed for every fold.
        Its Validation set is the fold's Records; its Training set, every other
        non-Test Record. It never holds a Test set Record: ask for the Test
        set with `torch_dataset`.
        """
        set_name = SetName(set_name)
        if set_name is SetName.TEST:
            msg = "A fold has no Test set; the Test set is the variant's own"
            raise ValueError(msg)
        non_test = (self._manifest["set"] != SetName.TEST.value).to_numpy()
        if len(folds) != non_test.sum():
            msg = (
                f"The folds name {len(folds)} Records, but the variant has "
                f"{non_test.sum()} outside the Test set; draw them with folds()"
            )
            raise ValueError(msg)
        k = int(folds.max()) + 1
        if not 0 <= fold < k:
            msg = f"Fold {fold} is not one of the {k} folds, 0 to {k - 1}"
            raise ValueError(msg)
        fold_of = np.full(len(self._manifest), -1)
        fold_of[non_test] = folds.to_numpy()
        in_fold = fold_of == fold
        return self._torch_dataset(
            in_fold if set_name is SetName.VALIDATION else non_test & ~in_fold,
            item_store_root=item_store_root,
            pipeline=pipeline,
            classes=classes,
        )

    def _torch_dataset(
        self,
        records: np.ndarray,
        *,
        item_store_root: pathlib.Path,
        pipeline: Callable[[pathlib.Path], torch.Tensor],
        classes: Sequence[str],
    ) -> LazyImageDataset:
        """Return the Records the mask `records` picks as a torch Dataset, in order."""
        if not self._finalized:
            msg = "Only a finalized Dataset Variant feeds an Experiment"
            raise FinalizedVariantError(msg)
        if self._spec.unit is not Unit.ITEM:
            msg = f"Loading a {self._spec.unit}-unit Dataset Variant"
            raise NotImplementedError(msg)
        index = {label: position for position, label in enumerate(classes)}
        chosen = self._manifest[records]
        unknown = sorted(set(chosen["label"].astype(str)) - set(index))
        if unknown:
            msg = f"Labels {unknown} are not among the classes {list(classes)}"
            raise ValueError(msg)
        return LazyImageDataset(
            image_paths=[find_item(item_store_root, h) for h in chosen["file_hash"]],
            labels=[index[str(label)] for label in chosen["label"]],
            pipeline=pipeline,
        )

    @classmethod
    def _from_store(
        cls,
        manifest: pd.DataFrame,
        spec: VariantSpec,
        profile: DatasetProfile,
        run_id: str,
        manifest_path: pathlib.Path,
    ) -> Self:
        variant = cls.__new__(cls)
        variant._source = manifest.drop(columns="set")  # noqa: SLF001
        variant._policy = profile.policy  # noqa: SLF001
        variant._embeddings = None  # noqa: SLF001
        variant._spec = spec  # noqa: SLF001
        variant._manifest = manifest  # noqa: SLF001
        variant._profile = profile  # noqa: SLF001
        variant._run_id = run_id  # noqa: SLF001
        variant._manifest_path = manifest_path  # noqa: SLF001
        variant._finalized = True  # noqa: SLF001
        return variant


def load_variant(store: ProjectStore, run_id: str) -> DatasetVariant:
    """Return the finalized Dataset Variant logged as `run_id` in `store`.

    Raise `VariantStoreError` unless the run is a `run_type=dataset` run that
    finished, and its Manifest, read from `store.variants`, still hashes to
    the run's `manifest_hash`.
    """
    client = MlflowClient(tracking_uri=store.tracking_uri)
    run = client.get_run(run_id)
    if run.data.tags.get("run_type") != RUN_TYPE:
        msg = f"Run {run_id} is not a finalized Dataset Variant"
        raise VariantStoreError(msg)
    if run.info.status != "FINISHED":
        msg = f"Run {run_id} is {run.info.status}, not FINISHED: never finalized"
        raise VariantStoreError(msg)
    digest = run.data.tags["manifest_hash"]
    manifest_path = store.variants / f"{digest}.csv"
    if not manifest_path.is_file():
        msg = f"No Manifest {manifest_path} for run {run_id}"
        raise VariantStoreError(msg)
    manifest = pd.read_csv(manifest_path)
    if manifest_hash(manifest) != digest:
        msg = f"{manifest_path} no longer hashes to {digest}"
        raise VariantStoreError(msg)
    description = _load_json(store, run_id, SPEC_ARTIFACT)
    spec = VariantSpec.from_store(description["spec"])
    profile = DatasetProfile.model_validate(_load_json(store, run_id, PROFILE_ARTIFACT))
    return DatasetVariant._from_store(  # noqa: SLF001
        manifest, spec, profile, run_id, manifest_path
    )


def _load_json(store: ProjectStore, run_id: str, artifact: str) -> Any:  # noqa: ANN401
    """Return the JSON artifact `artifact` of run `run_id`, parsed."""
    with tempfile.TemporaryDirectory() as folder:
        local = mlflow.artifacts.download_artifacts(
            run_id=run_id,
            artifact_path=artifact,
            dst_path=folder,
            tracking_uri=store.tracking_uri,
        )
        return json.loads(pathlib.Path(local).read_text())


def _store_manifest(
    manifest: pd.DataFrame, folder: pathlib.Path, digest: str
) -> pathlib.Path:
    """Write `manifest` read-only as `<folder>/<digest>.csv`; reuse an intact one.

    Raise `VariantStoreError` if a file of that name holds another Manifest.
    """
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{digest}.csv"
    if target.exists():
        if manifest_hash(pd.read_csv(target)) != digest:
            msg = f"{target} exists but doesn't hash to {digest}"
            raise VariantStoreError(msg)
        return target
    csv = manifest.to_csv(index=False, lineterminator="\n")
    write_durably(target, csv.encode("utf-8"))
    return target


def _existing_run(
    client: MlflowClient, experiment_id: str, digest: str, variant_hash: str
) -> str | None:
    """Return the finished run of this Manifest and variant hash, if any."""
    runs = client.search_runs(
        [experiment_id],
        filter_string=(
            f"tags.run_type = '{RUN_TYPE}' and tags.manifest_hash = '{digest}' "
            f"and tags.variant_hash = '{variant_hash}' "
            "and attributes.status = 'FINISHED'"
        ),
        max_results=1,
    )
    return runs[0].info.run_id if runs else None


def _params(spec: VariantSpec, digest: str) -> dict[str, str]:
    """Return the run's params: the Split Strategy and how the Split was drawn."""
    return {
        "name": spec.name,
        "unit": str(spec.unit),
        "split_strategy": spec.strategy.name,
        "split_shares": json.dumps(
            {str(s): str(share) for s, share in spec.strategy.shares.items()}
        ),
        "seed": str(spec.seed),
        "holdout": "none" if spec.holdout is None else ",".join(spec.holdout),
        "allow_leaking": str(spec.allow_leaking).lower(),
        "allow_unviable_strategy": str(spec.allow_unviable_strategy).lower(),
        "manifest_hash": digest,
    }


def _metrics(manifest: pd.DataFrame, profile: DatasetProfile) -> dict[str, float]:
    """Return the Dataset Profile's numbers, flattened to MLflow metric keys."""
    metrics = {
        "items": float(len(manifest)),
        "groups": float(effective_groups(manifest).nunique()),
        "leaking_groups": float(len(profile.leaking_groups)),
        **{f"class_balance/{k}": v for k, v in profile.class_balance.items()},
    }
    for set_name, counts in profile.examples_per_set.items():
        metrics.update(
            {f"examples/{set_name}/{k}": float(v) for k, v in counts.items()}
        )
    for set_name, shares in profile.class_balance_per_set.items():
        metrics.update({f"class_balance/{set_name}/{k}": v for k, v in shares.items()})
    for key in ("effective_sample_size", "intraclass_correlation", "diversity"):
        value = getattr(profile, key)
        if value is not None:
            metrics[key] = float(value)
    return metrics
