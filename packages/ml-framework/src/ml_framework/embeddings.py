"""Embed image Items as feature vectors, for the Dataset Profile's statistics.

The default is a ResNet-18 pretrained on ImageNet, run on the CPU with its
classifier removed: 512 features per image. The first call with pretrained
weights downloads them into torchvision's cache.
"""

import pathlib
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

# Seeds the untrained weights when `weights=None`, so embeddings repeat.
UNTRAINED_SEED = 0


def embed_images(
    paths: Sequence[pathlib.Path],
    *,
    weights: ResNet18_Weights | None = ResNet18_Weights.DEFAULT,
    batch_size: int = 64,
) -> np.ndarray:
    """Return one row of ResNet-18 features per image in `paths`, in order.

    Each image is read as RGB and prepared with the ImageNet transforms
    (resize, centre crop to 224, normalise). `weights=None` gives seeded,
    untrained weights: for tests, with nothing to download.
    """
    model = _feature_extractor(weights)
    prepare = ResNet18_Weights.DEFAULT.transforms()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = [
                prepare(Image.open(path).convert("RGB"))
                for path in paths[start : start + batch_size]
            ]
            batches.append(model(torch.stack(images)).numpy())
    return np.concatenate(batches)


def _feature_extractor(weights: ResNet18_Weights | None) -> torch.nn.Module:
    """Build a ResNet-18 on the CPU, in eval mode, with its classifier removed."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(UNTRAINED_SEED)
        model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    return model.eval()
