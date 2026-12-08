# The ML Framework is a separate package in this repo; Projects depend on it, never the reverse

The training setup is meant to serve other research and quality-control **Projects**, so the generic machinery becomes the **ML Framework** (`ml-framework`, imported as `ml_framework`). This covers the **Item Store**, **Manifests** and **Records**, **Splits**, the Architecture and Pipeline Stage interfaces, the Experiment declaration models, and reusable Architectures and Stages. The page-flip code becomes one **Project** that plugs into it. For now both live in this repo as a uv workspace: the ML Framework is the member `packages/ml-framework/`, with its own `pyproject.toml`, tests, `GLOSSARY.md` and `docs/adr/`, and the repo root is the page-flip Project. The two share commit history until the ML Framework's first version is good enough to stand alone. It is then moved out with `git filter-repo --subdirectory-filter packages/ml-framework`, which keeps its history. It is not published to PyPI.

Dependencies point one way. A Project imports the ML Framework; the ML Framework never imports a Project, never lists one as a dependency, and never names a Project's data (no "flip", "Frame" or "Recording"). The ML Framework's CI enforces this with an import scan and a forbidden-words check, because in one workspace the shared environment would otherwise let such an import run. Anything needed to get one Project's files into the system, such as parsing page-flip's folder layout into Records, belongs to that Project. Per-Project choices, such as image size, grayscale, training augmentations, number of outputs and Search Space bounds, live in the Project's Experiment declarations.

Each Project has its own **Item Store**, and the ML Framework has no default location for it: the store root is a required argument. Two Projects can share a store by passing the same root, but nothing does so by default. Different Projects rarely store identical files, and a store kept per Project can be backed up or deleted on its own.

## Considered Options

- **Two repos from the start.** This gives a cleaner boundary, but the code is still too intertwined. Every change that touches both would need two coordinated PRs, and the lockfile would have to pin a git commit.
- **One package with two subpackages.** Here the boundary is only a convention, and nothing stops page-flip names leaking into the generic code.
- **One Item Store shared across Projects** (this was ADR 0003). That needs a machine-wide location outside every repo, for almost no deduplication in practice.
