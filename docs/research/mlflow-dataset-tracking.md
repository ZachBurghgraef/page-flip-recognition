# Tracking finalized Dataset Variants in MLflow (with Optuna + Lightning)

Researched 2026-12-06 against the installed versions **MLflow 3.18.0, Optuna 5.1.0 (optuna-integration 5.1.0), Lightning 2.6.6**. Source links point at the matching git tags. Where the docs say nothing, the claim comes from the installed source, and the source is linked.

## TL;DR

Vocabulary, one line each:

- **Experiment**: a named container that groups runs "for a specific task" ([MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)). This setup uses one per project, e.g. "page flip".
- **Run**: one execution of code, with params, metrics, tags and artifacts attached ([MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)). Runs can be nested as parent/child.
- **Dataset input**: a small metadata record (name, digest, source URI, schema, profile) attached to a run with `mlflow.log_input` ([Dataset tracking](https://mlflow.org/docs/latest/ml/dataset/)). **It does not store the data.**
- **Artifact**: a file stored with a run, such as model weights, plots or a manifest parquet ([MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)).

Key facts:

1. MLflow datasets hold **only metadata**. A dataset row exists only inside one experiment and is created only when it is logged to a run. There is **no standalone, versioned dataset registry for classic ML** in MLflow 3. The only standalone dataset entity is the GenAI *evaluation dataset*.
2. **Runs can be searched by dataset**, across experiments, with `datasets.name` / `datasets.digest` / `datasets.context` filters ([Search runs](https://mlflow.org/docs/latest/ml/search/search-runs/)).
3. **Caveat:** the automatic digest of a pandas DataFrame hashes **only the first 10,000 rows**, plus the row count and column names ([source](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/digest_utils.py#L7-L47)). I confirmed that two manifests differing only at row 15,000 get the same digest. Pass your own `digest=` (at most 36 characters).
4. `optuna_integration.MLflowCallback` is **deprecated since v4.9.0** and scheduled for removal in v6.0.0. By default it **creates an experiment named after the Optuna study**, which conflicts with "experiment = project" ([docs](https://optuna-integration.readthedocs.io/en/stable/reference/generated/optuna_integration.MLflowCallback.html)). Lightning's `MLFlowLogger` creates its **own new run** unless given `run_id` ([docs](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.loggers.mlflow.html)).
5. **Recommendation (opinion, see section 4):** keep one experiment per project. In each project, log the finalized variant once as a dedicated "dataset-finalization" run tagged `run_type=dataset` (option b). The manifest and profile go on that run. Frames live in the content-addressed store, and the manifest is copied there too so it outlives any MLflow cleanup. Every training run calls `log_input` with an explicit content digest (the manifest's sha256, truncated) and tags its parent run with the variant id. DVC adds little unless you also want git-based data versioning.

---

## 1. What MLflow datasets are and what they store

### 1.1 Entities and fields

- A `Dataset` has a **name**, **digest**, **source**, and optional **schema** and **profile**. The `profile` and `schema` "are implementation-specific and may vary depending on the dataset type" ([Dataset tracking](https://mlflow.org/docs/latest/ml/dataset/)).
- `DatasetSource` "provides linked lineage to the original source of the data". `DatasetSource.load()` can download the data again ([Dataset tracking](https://mlflow.org/docs/latest/ml/dataset/)).
- Documented constructors are `from_pandas`, `from_numpy`, `from_spark`, `load_delta`, `from_polars`, `from_huggingface`, `from_tensorflow` and `get_source`. Documented sources are `FileSystemDatasetSource`, `HTTPDatasetSource`, `HuggingFaceDatasetSource`, `DeltaDatasetSource` and `SparkDatasetSource` ([mlflow.data API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.data.html)).
- Artifact-repository URI schemes (local paths, `s3://`, `gs://` and so on) are registered automatically as filesystem-style sources. `http(s)`, `runs:`, `models:`, `mlflow-artifacts:` and `dbfs` are excluded ([source](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/artifact_dataset_sources.py#L17-L30)). I verified that `from_pandas(df, source="runs:/<id>/manifest.parquet")` and a made-up `cas://...` URI both raise "Could not find a source information resolver". A local path resolves to source type `local`, and `s3://` resolves to `s3`. You can add custom schemes with `register_dataset_source` or an entry point ([source](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/dataset_source_registry.py#L119-L125)).
- `MetaDataset` is a "Dataset that only contains metadata ... useful when users only want to log metadata to MLflow without logging the actual data" ([source](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/meta_dataset.py#L10-L16)).

### 1.2 Metadata only, never contents

- In the SQL store, the `datasets` table has these columns: `dataset_uuid`, `experiment_id`, `name`, `digest`, `dataset_source_type`, `dataset_source` (text), `dataset_schema`, `dataset_profile`. The **primary key is (experiment_id, name, digest)**. No column holds row data ([source](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/store/tracking/dbmodels/models.py#L625-L700)).
- Runs are linked to datasets through `inputs` (source=DATASET, destination=RUN) and `input_tags`, where context is stored as the tag `mlflow.data.context` ([models.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/store/tracking/dbmodels/models.py#L702-L770), [mlflow_tags.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/utils/mlflow_tags.py)).
- The docs say the same for `MetaDataset`: "The dataset reference and schema are logged, but not the data itself" ([Dataset tracking](https://mlflow.org/docs/latest/ml/dataset/)). For `PandasDataset`, `to_dict()` serializes only name, digest, source, schema and profile ([source](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/pandas_dataset.py#L72-L85)).
- Size limits: name ≤ 500 characters, **digest ≤ 36 characters**, source ≤ 64 KB, schema ≈ 1 MB, profile ≈ 16 MB ([validation.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/utils/validation.py#L82-L89)). A full sha256 hex string (64 characters) is too long for the digest field.

### 1.3 How the digest is computed

- **Base class:** if you pass `digest=`, it is used as given. Otherwise `_compute_digest()` runs. MLflow recommends "a maximum digest length of 10 characters with an ideal length of 8" ([dataset.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/dataset.py#L17-L36)). The docs: "If unspecified, a digest is computed automatically" ([mlflow.data API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.data.html#mlflow.data.from_pandas)).
- **pandas:** `df.head(10000)`, keeping only string and numeric columns, then `pd.util.hash_pandas_object`, plus `len(df)` and the column names, then MD5 truncated to **8 hex characters** ([digest_utils.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/digest_utils.py#L7-L47), [L89-L108](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/digest_utils.py#L89-L108)). Consequences:
  - Rows after 10,000 do not affect the digest. I verified this: on a 20,000-row manifest, a split change at row 15,000 gave the same digest `fdcbd41c`, and a change at row 5 gave `7e1b193c`.
  - Column types other than string and number are ignored.
  - With only 8 hex characters, collisions are possible at scale.
- **numpy:** each of features and targets is flattened, and the first 10,000 elements are hashed with `pd.util.hash_array`, plus the shape. The result is MD5 truncated to 8 ([digest_utils.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/digest_utils.py#L50-L86)).
- **MetaDataset:** sha256 of `{name, source JSON, source type, schema}`, truncated to 8. This is **not based on content at all** ([meta_dataset.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/meta_dataset.py#L72-L85)).
- **Profiles:** a pandas profile is just `{num_rows, num_elements}` ([pandas_dataset.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/pandas_dataset.py#L114-L122)). A numpy profile holds shape, size and nbytes ([numpy_dataset.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/numpy_dataset.py#L90-L113)). To store EDA metrics in the profile you need a custom `Dataset` subclass. Otherwise put them in run metrics, tags or artifacts.

### 1.4 Can a dataset be logged without a run?

**No.**
- `mlflow.log_input` calls `_get_or_start_run()`, so it attaches the dataset to the active run and starts one if none is active ([fluent.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/tracking/fluent.py#L1456-L1491)).
- `MlflowClient.log_inputs` requires a `run_id` ([client.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/tracking/client.py#L2818-L2835)).
- The store looks up the run's `experiment_id` and deduplicates datasets **within that experiment** by (name, digest). The same variant logged in two experiments therefore becomes two dataset rows, linked only by having equal name and digest ([sqlalchemy_store.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/store/tracking/sqlalchemy_store.py#L2501-L2600)).

### 1.5 Searching runs by dataset

- Filter keys are `datasets.name`, `datasets.digest` and `datasets.context`, with string comparators. Examples: `datasets.digest IN ('s8ds293b','jks834s2')`, `datasets.context = "train"`. Search across all experiments with `search_all_experiments=True` ([Search runs](https://mlflow.org/docs/latest/ml/search/search-runs/)). The source allows the same three attributes ([search_utils.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/utils/search_utils.py#L191)).
- `OR` is not supported in filter strings ([Search runs](https://mlflow.org/docs/latest/ml/search/search-runs/)).

### 1.6 Is there a dataset registry or versioned dataset for classic ML?

**No.**
- The dataset-tracking docs present versioning as something you build yourself, using name suffixes like "-v1.0" and logged params. They describe no registry ([Dataset tracking](https://mlflow.org/docs/latest/ml/dataset/)).
- `mlflow.data.dataset_registry.DatasetRegistry` is a registry of *constructor functions*, not a store of datasets ([source](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/dataset_registry.py#L13-L30)).
- `MlflowClient.create_dataset` / `search_datasets` return **`EvaluationDataset`** objects from the GenAI evaluation-dataset feature ([client.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/tracking/client.py#L6496-L6533)). These are "curated sets of example inputs for testing GenAI apps". They store records of inputs and expectations, can be linked to several experiments, and "require an MLflow Tracking Server with a SQL backend" ([Evaluation datasets](https://mlflow.org/docs/latest/genai/datasets/)). They are designed for LLM evaluation records, not image-classifier manifests.

### 1.7 LoggedModel and the model registry

- In MLflow 3, "Models are now first-class entities", called LoggedModels, with their own UI page ([MLflow 3](https://mlflow.org/docs/latest/ml/mlflow-3/)).
- `mlflow.log_metric(..., model_id=..., dataset=...)` links a metric to both a LoggedModel and a dataset ([fluent.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/tracking/fluent.py#L1144-L1153); the REST API lists `model_id`, `dataset_name` and `dataset_digest` on LogMetric: [REST API](https://mlflow.org/docs/latest/api_reference/rest-api.html)).
- `search_logged_models(datasets=[{"dataset_name": ..., "dataset_digest": ...}])` filters and orders models by metrics computed on a given dataset ([Search logged models](https://mlflow.org/docs/latest/ml/search/search-models/)).
- A LoggedModel has a `source_run_id` back to the run that produced it ([logged_model.py](https://mlflow.org/docs/latest/api_reference/_modules/mlflow/entities/logged_model.html)). The model registry, in turn, references a model or run, so a registered model version can be traced back to the training run's dataset inputs.
- `log_inputs(models=...)` (a LoggedModel as a run *input*) is supported only on Databricks ([fluent.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/tracking/fluent.py#L1553-L1554)).
- Lightning's `MLFlowLogger(log_model=...)` logs checkpoints as **run artifacts**, not as LoggedModels ([Lightning docs](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.loggers.mlflow.html), [source](https://github.com/Lightning-AI/pytorch-lightning/blob/2.6.6/src/lightning/pytorch/loggers/mlflow.py#L329-L380)).

---

## 2. Options for recording a finalized Dataset Variant

These rules hold for every option:

- The `log_input` record holds metadata only (1.2).
- The pandas auto-digest misses rows after 10,000 (1.3). Supply `digest=<manifest sha256[:16]>` or similar.
- Dataset rows exist per experiment (1.4).

### (a) Shared "datasets" experiment, one run per variant

- **How it is logged:** a run in experiment `datasets`, tagged with project and variant id. The manifest parquet and profile JSON are artifacts. Profile numbers are metrics. Flags (imbalance, split viable) are tags. `log_input(variant_ds, context="finalized")`.
- **How a trial links back:** the training run in the project experiment calls `log_input` with the same name and digest, plus a tag `dataset_run_id=<run in datasets exp>`. The dataset rows are separate per experiment, so the link is the shared digest or the tag ([sqlalchemy_store](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/store/tracking/sqlalchemy_store.py#L2501-L2600)). Use `search_runs(search_all_experiments=True, filter_string="datasets.digest = '...'")` ([Search runs](https://mlflow.org/docs/latest/ml/search/search-runs/)).
- **Scaling to many projects:** one experiment grows with every variant of every project. You separate projects by tag filters (`tags.project = 'page_flip'`).
- **UI:** you can compare variants across projects in one table. Seeing which trials used a variant means jumping between experiments.
- **Trade-offs:** it stores dataset concerns centrally, which works if datasets are shared across projects. It breaks "experiment = project": project data history is not visible inside the project. Permissions and cleanup apply per experiment.

### (b) Dataset-finalization runs inside each project's experiment

- **How it is logged:** same contents as (a), but the run lives in the project experiment and is tagged `run_type=dataset` (training runs get `run_type=study` / `trial`). Run tags are arbitrary and searchable ([MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)).
- **How a trial links back:** `log_input` on the trial (or study parent) run, with the same name and digest, reuses **the same dataset row** because it is the same experiment ([sqlalchemy_store](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/store/tracking/sqlalchemy_store.py#L2531-L2545)). Add a tag `dataset_run_id` for one-click navigation.
- **Scaling to many projects:** each project holds its own data history, and the number of experiments equals the number of projects. Comparing across projects needs `search_all_experiments=True` with a tag filter.
- **UI:** the run table mixes dataset runs with study and trial runs. Filter with `tags.run_type = 'trial'`. Dataset runs have no training metrics, so they show blank columns in charts.
- **Trade-offs:** this matches the experiment-as-project model and needs no extra experiment. A variant shared by two projects is logged twice, once per project.

### (c) No dedicated run: only `log_input` on each training run

- **How it is logged:** each training (or study parent) run calls `log_input` with source = the manifest's URI in the content-addressed store (a local path or `s3://` resolves; a custom scheme needs registration, see 1.1). The profile goes in as metrics, tags or an artifact on *each* run, or only in the store.
- **How a trial links back:** by digest and source URI on the run itself.
- **Scaling to many projects:** smallest footprint. Variant metadata is repeated on every run that uses it.
- **UI:** a variant that has never been trained on is invisible in MLflow. There is no single place to see a variant's profile or flags. "List all variants" means taking the distinct datasets in the run inputs (the store's dataset summary query, capped at 1000; [sqlalchemy_store](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/store/tracking/sqlalchemy_store.py#L2028-L2060)).
- **Trade-offs:** the simplest option, but the store becomes the only record, so the "track every finalized variant forever" requirement lives entirely outside MLflow.

### (d) DVC alongside MLflow

- **How it is logged:** `dvc add` the manifest (and frames). A small `.dvc` pointer file goes into git, and the data goes to the DVC cache or remote, which is "content-addressable storage" keyed by MD5. Directories get a `.dir` JSON listing their file hashes ([DVC internal files](https://doc.dvc.org/user-guide/project-structure/internal-files), [DVC get started](https://doc.dvc.org/start)).
- **How a trial links back:** log the git commit and `.dvc` hash as tags or params (plus `log_input`). Restore with `git checkout <rev> <file>.dvc && dvc checkout` ([DVC get started](https://doc.dvc.org/start)).
- **Scaling to many projects:** the "data registry" pattern is a separate repo that other projects consume with `dvc get` / `dvc import`. It is described as "a package management system for data science" ([DVC data registry](https://doc.dvc.org/use-cases/data-registry)).
- **UI:** none in MLflow beyond what you log. Lineage lives in git history.
- **Trade-offs:** it duplicates your planned content-addressed store, since the DVC cache already is one, and adds a second tool and workflow. It is worth it if you want git-reviewed data changes and `dvc get` reuse across repos. It does not replace MLflow's run-to-data link.

### Comparison

| | (a) shared `datasets` exp | (b) dataset run per project exp | (c) log_input only | (d) DVC + MLflow |
|---|---|---|---|---|
| Variant recorded even if never trained on | Yes | Yes | **No** | Yes (git/DVC) |
| Profile/flags viewable in MLflow UI | Yes, one place | Yes, per project | Scattered across trial runs | Only if also logged |
| Trial → data link | digest + tag across experiments | same dataset row in same exp + tag | digest + source URI | git rev / DVC hash tag + digest |
| Keeps "experiment = project" | No (adds a cross-cutting exp) | **Yes** | Yes | Yes |
| Cross-project variant reuse | Natural | Logged twice | N/A | Natural (`dvc import`) |
| Extra tools | None | None | None | DVC + git discipline |
| UI noise | Low in projects | Dataset runs mixed with trials (tag filter) | None | None |
| Where data bytes live | Artifact store / CAS | Artifact store / CAS | CAS | DVC cache/remote |

---

## 3. How experiments, runs, nested runs and Optuna studies/trials map onto each other

### Optuna terms

- Trial is "a single call of the objective function". Study is "an optimization session, which is a set of trials" ([Optuna tutorial](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/001_first.html)).

### The pattern in MLflow's own docs

- An experiment is set with `mlflow.set_experiment(...)`. The **study is a parent run** ("A parent run is a run that contains all the child runs for different trials"). **Each trial is a child run**, created with `mlflow.start_run(nested=True, run_name=f"trial_{trial.number}")`. The best params and metrics plus `best_child_run_id` are logged on the parent ([MLflow HPO getting started](https://mlflow.org/docs/latest/ml/getting-started/hyperparameter-tuning/); also [parent/child runs tutorial](https://mlflow.org/docs/latest/ml/traditional-ml/tutorials/hyperparameter-tuning/part1-child-runs/)).
- Nesting is recorded as the system tag `mlflow.parentRunId`, present on "child runs only". Children are found with `tags.mlflow.parentRunId = '<id>'` ([Tracking API](https://mlflow.org/docs/latest/ml/tracking/tracking-api/)). `start_run(nested=True)` sets that tag ([fluent.py](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/tracking/fluent.py#L662)).
- In this setup, Experiment = project, parent run = Optuna study, child run = trial, and the dataset input goes on the parent and/or each child.

### optuna-integration `MLflowCallback`

- **Deprecated in v4.9.0, scheduled for removal in v6.0.0.** It "will be migrated to OptunaHub in the future" ([docs](https://optuna-integration.readthedocs.io/en/stable/reference/generated/optuna_integration.MLflowCallback.html), [Optuna v4.9.0 release notes](https://github.com/optuna/optuna/discussions/6700)).
- `create_experiment=True` (the default): "new MLflow experiment will be created for each optimization run, named after the Optuna study". Set it to `False` and pass `experiment_id` in `mlflow_kwargs` to use an existing experiment ([docs](https://optuna-integration.readthedocs.io/en/stable/reference/generated/optuna_integration.MLflowCallback.html)). In the source it calls `mlflow.set_experiment(study.study_name)` ([source](https://github.com/optuna/optuna-integration/blob/v5.1.0/optuna_integration/mlflow/mlflow.py#L170-L184)). **With the defaults, every study becomes its own experiment.**
- Nesting: `nest_trials` was replaced by `mlflow_kwargs={"nested": True}` ([docs](https://optuna-integration.readthedocs.io/en/stable/reference/generated/optuna_integration.MLflowCallback.html)).
- From the source, the callback runs **after** each trial. It opens a run named `str(trial.number)` (overridable), logs the objective value(s) as metrics (default name `value`), logs trial params, and sets tags such as number, state, direction, `*_distribution` and the trial user attrs ([source](https://github.com/optuna/optuna-integration/blob/v5.1.0/optuna_integration/mlflow/mlflow.py#L113-L131), [L186-L222](https://github.com/optuna/optuna-integration/blob/v5.1.0/optuna_integration/mlflow/mlflow.py#L186-L222)).
- The experimental `@callback.track_in_mlflow()` decorator instead opens the run *before* the objective runs. It stores its id in the trial system attr `mlflow_run_id`, so the callback reuses that run ([source](https://github.com/optuna/optuna-integration/blob/v5.1.0/optuna_integration/mlflow/mlflow.py#L133-L167)).

### Lightning `MLFlowLogger`

- `experiment_name` defaults to `"lightning_logs"`. `run_id`: "If not provided, a new run is started." `run_name` is stored as the `mlflow.runName` tag. `tags` are applied to the run ([docs](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.loggers.mlflow.html)).
- From the source, it finds the experiment by name and creates it if missing. It then uses `MlflowClient.create_run`, **not** the fluent `mlflow.start_run`, so it neither sees nor nests under an active fluent run. If `run_id` is given, it reuses that run and its experiment ([source](https://github.com/Lightning-AI/pytorch-lightning/blob/2.6.6/src/lightning/pytorch/loggers/mlflow.py#L155-L205)).
- Two ways to make a Lightning run a trial child:
  - Pass `run_id=<child run id>` from a run you opened with `mlflow.start_run(nested=True)`.
  - Pass `tags={"mlflow.parentRunId": parent_id}`. This is the same tag fluent nesting writes.

### Interaction pitfall

- If you use `MLflowCallback` (or your own `start_run(nested=True)`) together with an `MLFlowLogger` that has no `run_id`, each trial produces **two runs**: one from the callback or your code with the objective value, and one from Lightning with the training curves. The second may land in a different experiment ("lightning_logs" or the study name).
- Fix: open the trial run yourself and hand its id to `MLFlowLogger(run_id=...)`.

---

## 4. Recommendation (opinion, not a fact from the sources)

Option **(b)** plus the content-addressed store, with these specifics:

1. **One experiment per project.** Set it explicitly. Do not use `MLflowCallback` with defaults: it is deprecated, and it creates an experiment per study. Do what MLflow's tutorial does instead: open a parent run per study and `start_run(nested=True)` per trial, then pass the trial run id to `MLFlowLogger(run_id=...)`.
2. **A dataset-finalization run per variant**, tagged `run_type=dataset`, `dataset_variant=<id>`, and flags such as `class_imbalance=true` and `split_viable=true`.
   - Log Dataset Profile numbers as metrics. Log the manifest parquet and profile JSON as artifacts.
   - **Also** write the manifest into the content-addressed store under its own hash. Then the "indefinitely" requirement does not depend on MLflow's artifact store or on runs never being deleted.
   - Call `log_input(from_pandas(manifest, source=<CAS path>, name=<variant id>, digest=sha256(manifest_bytes)[:16]), context="finalized")`.
3. **Every study parent run and every trial child run** logs the same dataset with `context="train"` (optionally `"val"` and `"test"` as split-filtered datasets), plus the tag `dataset_run_id`. Because these are in the same experiment, they share the dataset row, and `datasets.digest = '<d>'` finds every trial trained on that exact manifest.
4. **Always pass an explicit digest.** The automatic pandas digest ignores rows after 10,000, and the MetaDataset digest ignores content (1.3).
5. **Skip DVC for now.** Your content-addressed store already does what DVC's cache would do. Reconsider if you want git-reviewed dataset changes or `dvc import` across repos.

Why (b) over (a): it keeps the user's experiment-as-project model, and lineage queries stay inside one experiment, which reuses the same dataset row. Cross-project reuse is still possible by digest with `search_all_experiments=True`.

Why (b) over (c): finalized variants are recorded, with profile and flags visible, even if no model was ever trained on them.

The cost is mixed run types in one table, which the `run_type` tag filter handles.

---

## Sources

MLflow docs
- https://mlflow.org/docs/latest/ml/tracking/
- https://mlflow.org/docs/latest/ml/tracking/tracking-api/
- https://mlflow.org/docs/latest/ml/dataset/
- https://mlflow.org/docs/latest/api_reference/python_api/mlflow.data.html
- https://mlflow.org/docs/latest/ml/search/search-runs/
- https://mlflow.org/docs/latest/ml/search/search-models/
- https://mlflow.org/docs/latest/ml/mlflow-3/
- https://mlflow.org/docs/latest/api_reference/_modules/mlflow/entities/logged_model.html
- https://mlflow.org/docs/latest/api_reference/rest-api.html
- https://mlflow.org/docs/latest/genai/datasets/
- https://mlflow.org/docs/latest/ml/getting-started/hyperparameter-tuning/
- https://mlflow.org/docs/latest/ml/traditional-ml/tutorials/hyperparameter-tuning/part1-child-runs/

MLflow source (tag v3.18.0)
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/digest_utils.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/dataset.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/pandas_dataset.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/numpy_dataset.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/meta_dataset.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/artifact_dataset_sources.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/dataset_source_registry.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/data/dataset_registry.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/tracking/fluent.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/tracking/client.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/store/tracking/dbmodels/models.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/store/tracking/sqlalchemy_store.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/utils/search_utils.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/utils/validation.py
- https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/utils/mlflow_tags.py

Optuna
- https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/001_first.html
- https://optuna-integration.readthedocs.io/en/stable/reference/generated/optuna_integration.MLflowCallback.html
- https://github.com/optuna/optuna-integration/blob/v5.1.0/optuna_integration/mlflow/mlflow.py
- https://github.com/optuna/optuna/discussions/6700 (v4.9.0 release notes)

Lightning
- https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.loggers.mlflow.html
- https://github.com/Lightning-AI/pytorch-lightning/blob/2.6.6/src/lightning/pytorch/loggers/mlflow.py

DVC (dvc.org/doc now redirects to doc.dvc.org)
- https://doc.dvc.org/start
- https://doc.dvc.org/user-guide/project-structure/internal-files
- https://doc.dvc.org/use-cases/data-registry
