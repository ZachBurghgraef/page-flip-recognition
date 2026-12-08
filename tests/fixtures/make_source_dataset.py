"""Regenerate the tiny Source Dataset fixture tree next to this script.

Run with `uv run python tests/fixtures/make_source_dataset.py`. Each Frame is an
8x8 solid-colour JPEG. Two Frames share their content on purpose, so the frame
store's "stored once" rule has something to catch, and `flip/0005_*` and
`notflip/0005_*` share a prefix, so the Recording ID clash is covered.
"""

import pathlib

from PIL import Image

ROOT = pathlib.Path(__file__).parent / "source_dataset"

FRAMES = {
    "training/flip/0001_000000001.jpg": (255, 0, 0),
    "training/flip/0001_000000002.jpg": (0, 255, 0),
    "training/flip/0005_000000003.jpg": (0, 0, 255),
    "training/notflip/0005_000000001.jpg": (255, 255, 255),
    "testing/flip/0001_000000004.jpg": (0, 0, 0),
    # Same content as training/notflip/0005_000000001.jpg.
    "testing/notflip/0005_000000002.jpg": (255, 255, 255),
}


def main() -> None:
    """Write every fixture Frame."""
    for relative, colour in FRAMES.items():
        path = ROOT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), colour).save(path, format="JPEG", quality=90)


if __name__ == "__main__":
    main()
