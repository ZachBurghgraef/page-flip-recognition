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

import json
import os
import pathlib
import tempfile
from collections.abc import Callable, Sequence
from typing import Any, Self

import mlflow.artifacts
import mlflow.data
import numpy as np
import pandas as pd
import torch
from mlflow import MlflowClient
from mlflow.entities import Dataset, DatasetInput, InputTag
from pydantic import BaseModel, ConfigDict, field_validator

from ml_framework.datasets import LazyImageDataset
from ml_framework.item_store import find_item
from ml_framework.manifest import manifest_hash
from ml_framework.profile import (
    DatasetProfile,
    ProfilePolicy,
    SetName,
    SplitStrategy,
    Unit,
    profile_dataset,
)
from ml_framework.project_store import ProjectStore
from ml_framework.splits import draw_split

DATASETS_EXPERIMENT = "datasets"
RUN_TYPE = "dataset"
# MLflow's dataset digest holds at most 36 characters (see
# docs/research/mlflow-dataset-tracking.md, 1.2).
DIGEST_LENGTH = 36
MANIFEST_ARTIFACT = "manifest.csv"
PROFILE_ARTIFACT = "profile.json"
SPEC_ARTIFACT = "variant.json"
READ_ONLY = 0o444


class FinalizedVariantError(RuntimeError):
    """A finalized Dataset Variant was changed, or a draft was used as final."""


class VariantStoreError(RuntimeError):
    """The Project store disagrees with a variant: a missing or altered Manifest."""


class VariantSpec(BaseModel):
    """How a Dataset Variant is drawn from its Source Dataset, chosen by a person.

    `holdout` names the Waves that form the Test set (None: drawn by Group).
    `allow_leaking` is the Project's explicit request to build a Split that
    puts a Group in more than one set; it is stored with the variant.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    unit: Unit
    strategy: SplitStrategy
    seed: int
    holdout: tuple[str, ...] | None = None
    allow_leaking: bool = False

    @field_validator("holdout", mode="before")
    @classmethod
    def _sorted_holdout(cls, holdout: object) -> object:
        """Keep a Holdout's Waves sorted, so the same Waves make the same spec."""
        if holdout is None or isinstance(holdout, str):
            return holdout
        return tuple(sorted(holdout))  # type: ignore[arg-type]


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
        manifest = draw_split(
            self._source,
            strategy=spec.strategy,
            seed=spec.seed,
            holdout=spec.holdout,
            allow_leaking=spec.allow_leaking,
        )
        self._spec = spec
        self._manifest = manifest
        self._profile = profile_dataset(
            manifest, unit=spec.unit, policy=self._policy, embeddings=self._embeddings
        )

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse every change once finalized."""
        if self._finalized:
            msg = "A finalized Dataset Variant can't be changed; derive a new one"
            raise FinalizedVariantError(msg)
        super().__setattr__(name, value)

    @property
    def spec(self) -> VariantSpec:
        """Return how this variant was drawn."""
        return self._spec

    @property
    def manifest(self) -> pd.DataFrame:
        """Return a copy of the Manifest, with its Split in the `set` column."""
        return self._manifest.copy()

    @property
    def manifest_hash(self) -> str:
        """Return the hash of the Manifest: this variant's identity, with its Unit."""
        return manifest_hash(self._manifest)

    @property
    def profile(self) -> DatasetProfile:
        """Return the Dataset Profile, counted in the variant's Unit."""
        return self._profile

    @property
    def flags(self) -> dict[str, bool]:
        """Return the Dataset Profile's flags, as logged to MLflow as tags.

        `leaking` and `imbalanced` always; `needs_fallback_strategy` when the
        policy names a fallback; `viable/<Split Strategy>` for each judged one.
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
        return flags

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
            msg = "A finalized Dataset Variant can't be changed; derive a new one"
            raise FinalizedVariantError(msg)
        self._draw(VariantSpec.model_validate({**self._spec.model_dump(), **changes}))

    def derive(self, **changes: Any) -> "DatasetVariant":  # noqa: ANN401
        """Return a new draft of the same Source Dataset, with `changes` to the spec."""
        spec = VariantSpec.model_validate({**self._spec.model_dump(), **changes})
        return DatasetVariant(
            self._source, spec, policy=self._policy, embeddings=self._embeddings
        )

    def finalize(self, store: ProjectStore, item_store_root: pathlib.Path) -> str:
        """Lock the variant, store its Manifest and log it to MLflow; return the run ID.

        Every Item must be in the Item Store at `item_store_root`. The Manifest
        is written read-only to `store.variants` as `<manifest hash>.csv`. If
        this store already holds a finalized variant with the same Manifest
        hash and Unit, it isn't logged again: its run ID is returned.
        """
        if self._finalized:
            msg = f"Already finalized as run {self._run_id}"
            raise FinalizedVariantError(msg)
        for file_hash in self._manifest["file_hash"]:
            find_item(item_store_root, file_hash)
        digest = self.manifest_hash
        manifest_path = _store_manifest(self._manifest, store.variants, digest)
        client = MlflowClient(tracking_uri=store.tracking_uri)
        experiment_id = _datasets_experiment(client, store)
        run_id = _existing_run(client, experiment_id, digest, self._spec.unit)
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
                "unit": str(self._spec.unit),
                **{key: str(value).lower() for key, value in self.flags.items()},
            },
        )
        run_id = run.info.run_id
        try:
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
            client.log_dict(run_id, self._spec.model_dump(mode="json"), SPEC_ARTIFACT)
            dataset = mlflow.data.from_pandas(
                self._manifest,
                source=str(manifest_path.resolve()),
                name=self._spec.name,
                digest=digest[:DIGEST_LENGTH],
            )
            client.log_inputs(
                run_id,
                datasets=[
                    DatasetInput(
                        Dataset(**dataset.to_dict()),
                        tags=[InputTag("mlflow.data.context", "finalized")],
                    )
                ],
            )
        except BaseException:
            client.set_terminated(run_id, status="FAILED")
            raise
        client.set_terminated(run_id)
        return run_id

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
        if not self._finalized:
            msg = "Only a finalized Dataset Variant feeds an Experiment"
            raise FinalizedVariantError(msg)
        if self._spec.unit is not Unit.ITEM:
            msg = f"Loading a {self._spec.unit}-unit Dataset Variant"
            raise NotImplementedError(msg)
        index = {label: position for position, label in enumerate(classes)}
        records = self._manifest[self._manifest["set"] == SetName(set_name).value]
        unknown = sorted(set(records["label"].astype(str)) - set(index))
        if unknown:
            msg = f"Labels {unknown} are not among the classes {list(classes)}"
            raise ValueError(msg)
        return LazyImageDataset(
            image_paths=[find_item(item_store_root, h) for h in records["file_hash"]],
            labels=[index[str(label)] for label in records["label"]],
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


def draft_variant(  # noqa: PLR0913
    source_manifest: pd.DataFrame,
    *,
    name: str,
    unit: Unit,
    strategy: SplitStrategy,
    seed: int,
    holdout: Sequence[str] | None = None,
    allow_leaking: bool = False,
    policy: ProfilePolicy | None = None,
    embeddings: np.ndarray | None = None,
) -> DatasetVariant:
    """Draft a Dataset Variant from a Source Dataset's Manifest.

    The Split Strategy is passed explicitly: nothing is picked automatically.
    See `VariantSpec` for the fields and `DatasetVariant` for the rest.
    """
    spec = VariantSpec(
        name=name,
        unit=unit,
        strategy=strategy,
        seed=seed,
        holdout=holdout,
        allow_leaking=allow_leaking,
    )
    return DatasetVariant(source_manifest, spec, policy=policy, embeddings=embeddings)


def load_variant(store: ProjectStore, run_id: str) -> DatasetVariant:
    """Return the finalized Dataset Variant logged as `run_id` in `store`.

    Its Manifest is read from `store.variants` and must still hash to the
    run's `manifest_hash`; raise `VariantStoreError` if it is missing or not.
    """
    client = MlflowClient(tracking_uri=store.tracking_uri)
    run = client.get_run(run_id)
    if run.data.tags.get("run_type") != RUN_TYPE:
        msg = f"Run {run_id} is not a finalized Dataset Variant"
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
    spec = VariantSpec.model_validate(_load_json(store, run_id, SPEC_ARTIFACT))
    profile = DatasetProfile.model_validate(_load_json(store, run_id, PROFILE_ARTIFACT))
    return DatasetVariant._from_store(  # noqa: SLF001
        manifest, spec, profile, run_id, manifest_path
    )


def _load_json(store: ProjectStore, run_id: str, artifact: str) -> object:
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
    fd, partial_name = tempfile.mkstemp(dir=folder, prefix=f".{target.name}.")
    partial = pathlib.Path(partial_name)
    try:
        with os.fdopen(fd, "w", newline="") as partial_file:
            manifest.to_csv(partial_file, index=False, lineterminator="\n")
            partial_file.flush()
            os.fsync(partial_file.fileno())
        partial.chmod(READ_ONLY)
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return target


def _datasets_experiment(client: MlflowClient, store: ProjectStore) -> str:
    """Return the ID of the store's `datasets` experiment, creating it if needed."""
    experiment = client.get_experiment_by_name(DATASETS_EXPERIMENT)
    if experiment is not None:
        return experiment.experiment_id
    return client.create_experiment(
        DATASETS_EXPERIMENT, artifact_location=store.artifacts.resolve().as_uri()
    )


def _existing_run(
    client: MlflowClient, experiment_id: str, digest: str, unit: Unit
) -> str | None:
    """Return the run already finalizing this Manifest in this Unit, if any."""
    runs = client.search_runs(
        [experiment_id],
        filter_string=(
            f"tags.run_type = '{RUN_TYPE}' and tags.manifest_hash = '{digest}' "
            f"and tags.unit = '{unit}' and attributes.status = 'FINISHED'"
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
        "manifest_hash": digest,
    }


def _metrics(manifest: pd.DataFrame, profile: DatasetProfile) -> dict[str, float]:
    """Return the Dataset Profile's numbers, flattened to MLflow metric keys."""
    metrics = {
        "items": float(len(manifest)),
        "groups": float(manifest["group"].nunique()),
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
