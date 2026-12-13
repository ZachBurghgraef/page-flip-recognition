"""Build and finalize page-flip's first three Dataset Variants (ADR 0002, #6).

    uv run python -m page_flip_recognition.dataset_variants SOURCE_ROOT \
        [--item-store-root DIR] [--project-store-root DIR] [--untrained-weights] \
        [--dry-run]

All three use the same Frames, from the Source Dataset at SOURCE_ROOT (the
repo's is `data/raw/images`):

1. `frame-holdout-testing`: Frame unit, Holdout = Wave `testing` as the Test
   set and 70:10 of the rest, opted in as a
   leaking Split, so the leak of the provider's split can be measured.
2. `frame-grouped`: Frame unit, the default Split grouped by Recording.
3. `recording-grouped`: Recording unit, the default Split, opted in to a Split
   Strategy the Dataset Profile marks not viable (none is, in Recordings).

The Split Strategies and seed are page-flip's choices, made here by a person
(nothing is picked automatically). Each variant is finalized into the Project
store (`paths.PROJECT_STORE_ROOT` by default): its Manifest under `variants/`
and a run in MLflow's `datasets` experiment. Running again finalizes nothing
twice: an unchanged variant returns its existing run. The command prints each
variant's run ID, flags and recommended Split Strategy (advice only; no
cross-validation k, which isn't offered for a neural network, ML Framework
ADR 0007). `--dry-run` only drafts them and prints the same, without run
IDs, so a person can check them before anything is finalized.

`--untrained-weights` embeds with untrained weights instead of the pretrained
download, for smoke runs; the diversity measures then mean nothing.
"""

import argparse
import functools
import pathlib
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction

import numpy as np
from ml_framework.embeddings import embed_images
from ml_framework.profile import SetName, SplitStrategy, Unit
from ml_framework.project_store import ProjectStore
from ml_framework.variants import DatasetVariant, VariantSpec

from page_flip_recognition import paths
from page_flip_recognition.dataset_profile import PROFILE_POLICY
from page_flip_recognition.source_dataset import ingest_source_dataset

# A label's index is its model output: Flip is the positive class.
CLASSES = ("Not-flip", "Flip")
SEED = 0
_STRATEGIES = {strategy.name: strategy for strategy in PROFILE_POLICY.split_strategies}
# With a Holdout as the Test set: 70/10/20's 70:10, so Validation is one eighth
# of the `training` Wave.
HOLDOUT_STRATEGY = SplitStrategy(
    name="70:10",
    shares={SetName.TRAINING: Fraction(7, 8), SetName.VALIDATION: Fraction(1, 8)},
)


# 70/10/20 is viable in Frames. In Recordings no Strategy is viable (#5);
# 60/20/20 gives the Validation and Test sets the most Not-flip Recordings
# (about 10 each).
VARIANTS = (
    VariantSpec(
        name="frame-holdout-testing",
        unit=Unit.ITEM,
        strategy=HOLDOUT_STRATEGY,
        seed=SEED,
        holdout=("testing",),
        allow_leaking=True,
    ),
    VariantSpec(
        name="frame-grouped",
        unit=Unit.ITEM,
        strategy=_STRATEGIES["70/10/20"],
        seed=SEED,
    ),
    VariantSpec(
        name="recording-grouped",
        unit=Unit.GROUP,
        strategy=_STRATEGIES["60/20/20"],
        seed=SEED,
        allow_unviable_strategy=True,
    ),
)


def draft_variants(
    source_root: pathlib.Path,
    item_store_root: pathlib.Path,
    *,
    embed: Callable[[Sequence[pathlib.Path]], np.ndarray] | None = embed_images,
    specs: Sequence[VariantSpec] = VARIANTS,
) -> list[DatasetVariant]:
    """Ingest the Source Dataset and draft one Dataset Variant per spec.

    Every Frame is stored in the Item Store at `item_store_root`. `embed`
    gives the profiles' effective sample size and diversity; None skips them.
    """
    manifest = ingest_source_dataset(source_root, item_store_root)
    embeddings = (
        None
        if embed is None
        else embed([source_root / path for path in manifest["original_path"]])
    )
    return [
        DatasetVariant(manifest, spec, policy=PROFILE_POLICY, embeddings=embeddings)
        for spec in specs
    ]


def build_variants(
    source_root: pathlib.Path,
    item_store_root: pathlib.Path,
    store: ProjectStore,
    *,
    embed: Callable[[Sequence[pathlib.Path]], np.ndarray] | None = embed_images,
    specs: Sequence[VariantSpec] = VARIANTS,
) -> list[DatasetVariant]:
    """Draft every spec's Dataset Variant and finalize it into `store`."""
    variants = draft_variants(source_root, item_store_root, embed=embed, specs=specs)
    for variant in variants:
        variant.finalize(store, item_store_root)
    return variants


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line, build the three variants and print their runs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source_root", type=pathlib.Path)
    parser.add_argument(
        "--item-store-root", type=pathlib.Path, default=paths.ITEM_STORE_ROOT
    )
    parser.add_argument(
        "--project-store-root", type=pathlib.Path, default=paths.PROJECT_STORE_ROOT
    )
    parser.add_argument("--untrained-weights", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="draft and print flags only"
    )
    args = parser.parse_args(argv)

    embed = (
        functools.partial(embed_images, weights=None)
        if args.untrained_weights
        else embed_images
    )
    if args.dry_run:
        variants = draft_variants(args.source_root, args.item_store_root, embed=embed)
    else:
        variants = build_variants(
            args.source_root,
            args.item_store_root,
            ProjectStore(args.project_store_root),
            embed=embed,
        )
    for variant in variants:
        flags = ", ".join(f"{key}={value}" for key, value in variant.flags.items())
        status = "draft" if variant.run_id is None else f"run {variant.run_id}"
        advice = ", ".join(f"{k}={v}" for k, v in variant.recommendation.items())
        sys.stdout.write(f"{variant.spec.name}: {status} ({flags}) [{advice}]\n")


if __name__ == "__main__":
    main()
