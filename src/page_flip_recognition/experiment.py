"""page-flip's Experiment declarations, and the commands to check and run them.

    uv run python -m page_flip_recognition.experiment check FILE...
    uv run python -m page_flip_recognition.experiment run FILE
    uv run python -m page_flip_recognition.experiment schema

Each file under `experiments/` binds one `Experiment` to `EXPERIMENT`
(ADR 0004). `Experiment` is the ML Framework's `ExperimentDeclaration` with
page-flip's name, the Architectures `load_architectures` registers, and a
`Study` whose objective and additional metrics are page-flip's metrics.
`check` passes one real batch of a declared Experiment forward, using
page-flip's stores, classes and number of outputs. `run` runs its Study in
page-flip's Project store and registers its Candidate (ADR 0003), with
page-flip's Training Components and `RUN_OPTIONS`. `schema` prints the JSON
Schema a web client can build declarations from.
"""

import argparse
import json
import os
import pathlib
import sys
from collections.abc import Sequence
from typing import Literal

import optuna
from ml_framework.architectures import load_architectures
from ml_framework.experiments import (
    Bootstrap,
    CheckResult,
    ExperimentDeclaration,
    Registration,
    RunOptions,
    StudyResult,
    StudySettings,
    architecture_choice,
    load_declaration,
    metric_choice,
    source_tags,
)
from ml_framework.experiments import check as check_experiment
from ml_framework.experiments import run as run_experiment
from ml_framework.project_store import ProjectStore

from page_flip_recognition import paths
from page_flip_recognition.dataset_variants import CLASSES
from page_flip_recognition.training_components import (
    NUM_OUTPUTS,
    TRAINING_COMPONENTS,
)

ArchitectureName = architecture_choice(load_architectures())
MetricName = metric_choice(TRAINING_COMPONENTS.metrics)


class Study(StudySettings):
    """page-flip's Study settings: metrics from its binary classification set."""

    objective: MetricName  # type: ignore[valid-type]
    additional_metrics: tuple[MetricName, ...] = ()  # type: ignore[valid-type]


class Experiment(ExperimentDeclaration):
    """One page-flip Experiment, as a person declares it."""

    project: Literal[paths.PROJECT_NAME] = paths.PROJECT_NAME  # type: ignore[valid-type]
    architecture: ArchitectureName  # type: ignore[valid-type]
    study: Study


PROJECT = Experiment.model_fields["project"].default
CUDA_ALLOC_CONF = "PYTORCH_CUDA_ALLOC_CONF"


# The one seed of page-flip's Studies: weights, data order and Augmentations,
# the sampler and the bootstrap.
SEED = 0


def run_options() -> RunOptions:
    """Return how page-flip runs a Study: page-flip's choices, not the Framework's.

    Seeded at `SEED` and deterministic, so a Study run again on the same
    machine trains the same weights; Optuna's TPE sampler and median pruner;
    batches of 32 when the Search Space doesn't tune them; four loader
    workers; a 95% interval from 1000 resamples of whole Recordings; the
    repo's git commit; and a Candidate registered with onnxruntime and numpy
    as its only requirements, no input example, loaded on CPU.
    """
    return RunOptions(
        seed=SEED,
        deterministic=True,
        batch_size=32,
        sampler=optuna.samplers.TPESampler(seed=SEED),
        sampler_seed=SEED,
        pruner=optuna.pruners.MedianPruner(),
        bootstrap=Bootstrap(resamples=1000, confidence=0.95, seed=SEED),
        source_tags=source_tags(paths.REPO_ROOT),
        num_workers=4,
        registration=Registration(
            requirements=("onnxruntime", "numpy"),
            input_example=False,
            execution_providers=("CPUExecutionProvider",),
        ),
    )


def check(
    declaration: ExperimentDeclaration,
    *,
    store: ProjectStore | None = None,
    item_store_root: pathlib.Path = paths.ITEM_STORE_ROOT,
) -> CheckResult:
    """Pass one real batch of `declaration` forward, from page-flip's stores.

    `store` is page-flip's Project store (`paths.PROJECT_STORE_ROOT`) unless
    given. Raises as `ml_framework.experiments.check` does.
    """
    return check_experiment(
        declaration,
        store=store or ProjectStore(paths.PROJECT_STORE_ROOT),
        item_store_root=item_store_root,
        classes=CLASSES,
        num_outputs=NUM_OUTPUTS,
    )


def run(
    declaration: ExperimentDeclaration,
    *,
    store: ProjectStore | None = None,
    item_store_root: pathlib.Path = paths.ITEM_STORE_ROOT,
    options: RunOptions | None = None,
) -> StudyResult:
    """Run `declaration`'s Study in page-flip's stores and register its Candidate.

    `store` is page-flip's Project store unless given, and `options`
    `run_options()`. Raises as `ml_framework.experiments.run` does.
    """
    return run_experiment(
        declaration,
        store=store or ProjectStore(paths.PROJECT_STORE_ROOT),
        item_store_root=item_store_root,
        classes=CLASSES,
        num_outputs=NUM_OUTPUTS,
        components=TRAINING_COMPONENTS,
        options=options or run_options(),
    )


def load(path: pathlib.Path) -> ExperimentDeclaration:
    """Run a declaration file and return its `EXPERIMENT`, a page-flip Experiment.

    Raise TypeError if it declares another Project's Experiment.
    """
    declaration = load_declaration(path)
    # Compared by name, not class: run as `-m`, this module is `__main__`, and
    # the file imports a second copy of `Experiment`.
    if declaration.project != PROJECT:
        msg = f"{path} declares a {declaration.project!r} Experiment, not {PROJECT!r}"
        raise TypeError(msg)
    return declaration


def main(argv: Sequence[str] | None = None) -> None:
    """Check or run declaration files, or print the JSON Schema."""
    # Deterministic CUDA kernels need more scratch memory, and a batch-64
    # Trial of 512x512 Frames then fragments an 8 GB card into running out.
    # Expandable segments let the allocator grow blocks instead. It must be
    # set before anything touches CUDA, and a person's own setting wins.
    os.environ.setdefault(CUDA_ALLOC_CONF, "expandable_segments:True")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check_command = commands.add_parser("check", help="pass one real batch forward")
    check_command.add_argument("files", type=pathlib.Path, nargs="+")
    run_command = commands.add_parser("run", help="run the Study")
    run_command.add_argument("file", type=pathlib.Path)
    for command in (check_command, run_command):
        command.add_argument(
            "--project-store-root", type=pathlib.Path, default=paths.PROJECT_STORE_ROOT
        )
        command.add_argument(
            "--item-store-root", type=pathlib.Path, default=paths.ITEM_STORE_ROOT
        )
    commands.add_parser("schema", help="print the declarations' JSON Schema")
    args = parser.parse_args(argv)

    if args.command == "schema":
        sys.stdout.write(json.dumps(Experiment.model_json_schema(), indent=2) + "\n")
        return
    store = ProjectStore(args.project_store_root)
    if args.command == "run":
        result = run(load(args.file), store=store, item_store_root=args.item_store_root)
        interval = result.test_interval
        sys.stdout.write(
            f"{args.file}: Candidate is Trial {result.candidate_trial} "
            f"(run {result.candidate_run_id}, model version {result.model_version}); "
            f"Test set objective {interval.estimate:.4f}, "
            f"{interval.confidence:.0%} interval [{interval.low:.4f}, "
            f"{interval.high:.4f}]\n"
        )
        return
    for path in args.files:
        result = check(load(path), store=store, item_store_root=args.item_store_root)
        sys.stdout.write(
            f"{path}: ok, input {result.input_shape}, "
            f"batch {result.batch_shape} -> {result.output_shape}\n"
        )
        for advice in result.recommendations:
            sys.stdout.write(f"  recommended: {advice}\n")


if __name__ == "__main__":
    main()
