"""Image embeddings for the Dataset Profile (#5).

Only shape and determinism are tested, on noise images with untrained weights
(`weights=None`), so no test downloads anything. Whether the pretrained
features mean anything is not tested here.
"""

import pathlib

import numpy as np
import torch

from ml_framework.embeddings import embed_images
from ml_framework.testing import paths_per_folder, write_noise_images

# A ResNet-18 with its classifier removed gives 512 features per image.
RESNET18_FEATURES = 512


def test_each_image_gives_one_row_of_resnet18_features(
    tmp_path: pathlib.Path,
) -> None:
    """Three images of different sizes: a 3 x 512 array."""
    paths = write_noise_images(tmp_path, paths_per_folder({"a": 2}), size=(40, 30))
    paths += write_noise_images(tmp_path, ["b/000000.jpg"], size=(16, 64), seed=1)

    embeddings = embed_images(paths, weights=None)

    assert embeddings.shape == (3, RESNET18_FEATURES)


def test_the_same_images_give_the_same_embeddings(tmp_path: pathlib.Path) -> None:
    """Untrained weights are seeded, and batching doesn't change a row.

    Rows are compared to 1e-5, not bit for bit: CPU kernels may sum in a
    different order for a different batch size.
    """
    paths = write_noise_images(tmp_path, paths_per_folder({"a": 5}), size=(32, 32))

    first = embed_images(paths, weights=None, batch_size=2)
    torch.rand(1)  # Callers use the global RNG in between; it mustn't matter.
    second = embed_images(paths, weights=None, batch_size=5)

    np.testing.assert_allclose(first, second, rtol=1e-5, atol=1e-5)
