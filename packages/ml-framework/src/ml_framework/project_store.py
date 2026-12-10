"""Where one Project keeps its MLflow tracking store and finalized Manifests (ADR 0003).

The ML Framework has no default location: a Project names the root, such as
`outputs/projects/<project>/`, and everything below it is laid out here.
"""

import dataclasses
import pathlib


@dataclasses.dataclass(frozen=True)
class ProjectStore:
    """One Project's store, rooted at a folder the Project chooses."""

    root: pathlib.Path

    @property
    def tracking_uri(self) -> str:
        """Return the MLflow tracking URI of `<root>/mlflow.db`."""
        return f"sqlite:///{self.root.resolve() / 'mlflow.db'}"

    @property
    def artifacts(self) -> pathlib.Path:
        """Return the folder MLflow keeps this store's run artifacts in."""
        return self.root / "mlartifacts"

    @property
    def variants(self) -> pathlib.Path:
        """Return the folder holding each finalized variant's Manifest, read-only.

        Each is `<manifest hash>.csv`, so it outlives any MLflow cleanup.
        """
        return self.root / "variants"
