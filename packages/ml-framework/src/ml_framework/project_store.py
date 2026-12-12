"""Where one Project keeps its MLflow and Optuna stores and Manifests (ADR 0003).

The ML Framework has no default location: a Project names the root, such as
`outputs/projects/<project>/`, and everything below it is laid out here.
"""

import dataclasses
import pathlib

from mlflow import MlflowClient


@dataclasses.dataclass(frozen=True)
class ProjectStore:
    """One Project's store, rooted at a folder the Project chooses."""

    root: pathlib.Path

    @property
    def tracking_uri(self) -> str:
        """Return the MLflow tracking URI of `<root>/mlflow.db`."""
        return f"sqlite:///{self.root.resolve() / 'mlflow.db'}"

    @property
    def optuna_storage(self) -> str:
        """Return the Optuna storage URL of `<root>/optuna.db`, which keeps Studies."""
        return f"sqlite:///{self.root.resolve() / 'optuna.db'}"

    @property
    def artifacts(self) -> pathlib.Path:
        """Return the folder MLflow keeps this store's run artifacts in."""
        return self.root / "mlartifacts"

    @property
    def checkpoints(self) -> pathlib.Path:
        """Return the folder holding each Trial's checkpoints, by Study run."""
        return self.root / "checkpoints"

    @property
    def variants(self) -> pathlib.Path:
        """Return the folder holding each finalized variant's Manifest, read-only.

        Each is `<manifest hash>.csv`, so it outlives any MLflow cleanup.
        """
        return self.root / "variants"

    def experiment_id(self, client: MlflowClient, name: str) -> str:
        """Return the ID of the store's MLflow experiment `name`, creating it if needed.

        A new experiment keeps its artifacts under `artifacts`, inside the store.
        """
        experiment = client.get_experiment_by_name(name)
        if experiment is not None:
            return experiment.experiment_id
        return client.create_experiment(
            name, artifact_location=self.artifacts.resolve().as_uri()
        )
