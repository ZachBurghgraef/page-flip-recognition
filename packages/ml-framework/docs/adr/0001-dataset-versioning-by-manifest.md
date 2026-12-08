# Dataset versions are Manifests over hash-addressed Items; the Source Dataset is only ever added to

The **Source Dataset** (the **Items** as received, labelled by **Wave**) is never changed, only added to. Every change to the data (a new **Split**, added or relabelled **Items**) creates a new **Dataset Variant**, tracked separately. A variant is stored as a **Manifest**: one **Record** per **Item**, giving its file hash, label, **Group**, **Wave** and assigned set. Item files are stored once each in the Project's **Item Store**, keyed by their file hash, so variants share files instead of copying the whole dataset. Preprocessing and Augmentation outputs are never stored; they are recomputed from the manifest, the **Pipeline Stage** versions and a seed. The manifest's hash is logged to MLflow as the dataset's identity on every **Trial**. We chose this so that any past result can be retrained or re-validated against the exact Items it used, and so the setup carries over to projects where data keeps arriving.

## Considered Options

- **Copy each dataset version in full.** Simple, but costs about 912 MB per version and doesn't show what changed between versions.
- **Store preprocessed tensors.** Ties the stored data to one Preprocessing version, so changing an image size would invalidate every stored version.
- **MLflow datasets alone.** They store only metadata (name, digest, source, schema), not contents, so they can't restore a dataset. MLflow 3 has no versioned dataset registry for classic ML. Their automatic pandas digest looks only at the first 10,000 rows, so we pass our own manifest hash as the digest. See `docs/research/mlflow-dataset-tracking.md`.
- **DVC.** A reasonable later swap for the file store; not adopted now because the data here never changes.
