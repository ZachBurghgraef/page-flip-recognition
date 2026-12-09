"""Profile page-flip's Source Dataset and write both profiles as JSON.

    python -m page_flip_recognition.profile_source_dataset SOURCE_ROOT \
        [--store-root DIR] --out profile.json [--untrained-weights]

The JSON maps each Unit ("item" for Frames, "group" for Recordings) to its
Dataset Profile. `--untrained-weights` skips the pretrained download, for
smoke runs; its diversity measures mean nothing.
"""

import argparse
import functools
import json
import pathlib
from collections.abc import Sequence

from ml_framework.embeddings import embed_images

from page_flip_recognition import paths
from page_flip_recognition.dataset_profile import profile_source_dataset


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line, profile the Source Dataset and write the JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source_root", type=pathlib.Path)
    parser.add_argument(
        "--store-root", type=pathlib.Path, default=paths.ITEM_STORE_ROOT
    )
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--untrained-weights", action="store_true")
    args = parser.parse_args(argv)

    embed = (
        functools.partial(embed_images, weights=None)
        if args.untrained_weights
        else embed_images
    )
    profiles = profile_source_dataset(args.source_root, args.store_root, embed=embed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                str(unit): profile.model_dump(mode="json")
                for unit, profile in profiles.items()
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
