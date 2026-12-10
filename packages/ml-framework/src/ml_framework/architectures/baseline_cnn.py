"""A small convolutional Architecture for binary image classification."""

import torch
from torch import nn

from ml_framework.architectures.base import Architecture
from ml_framework.architectures.registry import register_architecture
from ml_framework.architectures.search_space import Choice, FloatRange, SearchSpace
from ml_framework.pipelines import ImageShape
from ml_framework.profile import Unit

CONV_CHANNELS = (16, 32, 64)
POOLED_SIZE = (8, 8)


@register_architecture
class BaselineCNN(Architecture):
    """Three conv blocks and a dense head that output one logit per image.

    Each conv block halves the height and width; the result is pooled to 8x8
    before the head, so any input of at least 8x8 works.
    """

    name = "baseline_cnn"
    unit = Unit.ITEM
    search_space = SearchSpace(
        learning_rate=FloatRange(1e-5, 1e-2, log=True),
        weight_decay=FloatRange(1e-8, 1e-2, log=True),
        hidden_size=Choice([32, 64, 128, 256]),
        batch_size=Choice([16, 32, 64]),
        dropout_rate=FloatRange(0.2, 0.6),
    )

    def build_network(
        self,
        input_shape: ImageShape,
        hidden_size: int = 128,
        dropout_rate: float = 0.25,
    ) -> nn.Module:
        """Return the conv blocks and a head sized from `input_shape`."""
        blocks: list[nn.Module] = []
        in_channels = int(input_shape.channels)
        for out_channels in CONV_CHANNELS:
            blocks += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(p=dropout_rate),
            ]
            in_channels = out_channels
        features = nn.Sequential(
            *blocks, nn.AdaptiveAvgPool2d(POOLED_SIZE), nn.Flatten()
        )

        # Run one blank input through, so the head's size follows the input shape.
        blank = torch.zeros(
            1, int(input_shape.channels), input_shape.height, input_shape.width
        )
        with torch.no_grad():
            flattened = features(blank).shape[1]

        return nn.Sequential(
            features,
            nn.Linear(flattened, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_size, 1),
        )
