"""page-flip's Experiment declarations, and the commands to check them.

    uv run python -m page_flip_recognition.experiment check FILE...
    uv run python -m page_flip_recognition.experiment schema

Each file under `experiments/` binds one `Experiment` to `EXPERIMENT`
(ADR 0004). `Experiment` is the ML Framework's `ExperimentDeclaration` with
page-flip's name, the Architectures `load_architectures` registers, and a
`Study` whose objective and additional metrics are page-flip's metrics.
`check` passes one real batch of a declared Experiment forward, using
page-flip's stores, classes and number of outputs. `schema` prints the JSON
Schema a web client can build declarations from.
"""

import argparse
import json
import pathlib
import sys
from collections.abc import Sequence
from typing import Literal

from ml_framework.architectures import load_architectures
from ml_framework.experiments import (
    CheckResult,
    ExperimentDeclaration,
    StudySettings,
    architecture_choice,
    load_declaration,
    metric_choice,
)
from ml_framework.experiments import check as check_experiment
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
    """Check declaration files, or print the JSON Schema."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check_command = commands.add_parser("check", help="pass one real batch forward")
    check_command.add_argument("files", type=pathlib.Path, nargs="+")
    check_command.add_argument(
        "--project-store-root", type=pathlib.Path, default=paths.PROJECT_STORE_ROOT
    )
    check_command.add_argument(
        "--item-store-root", type=pathlib.Path, default=paths.ITEM_STORE_ROOT
    )
    commands.add_parser("schema", help="print the declarations' JSON Schema")
    args = parser.parse_args(argv)

    if args.command == "schema":
        sys.stdout.write(json.dumps(Experiment.model_json_schema(), indent=2) + "\n")
        return
    store = ProjectStore(args.project_store_root)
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
