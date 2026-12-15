"""A small convolutional Architecture for images."""

import torch
import torch.nn.functional as F
from torch import nn

from ml_framework.architectures.base import Architecture
from ml_framework.architectures.registry import register_architecture
from ml_framework.architectures.search_space import Choice, FloatRange, SearchSpace
from ml_framework.profile import Unit

CONV_CHANNELS = (16, 32, 64)
POOLED_SIZE = (8, 8)


class AdaptiveAvgPool2d(nn.Module):
    """`nn.AdaptiveAvgPool2d`, with a backward that is deterministic on CUDA.

    PyTorch's own has no deterministic CUDA backward, so
    `torch.use_deterministic_algorithms(True)`, which Lightning's
    `Trainer(deterministic=True)` sets, refuses to train through it. When the
    input divides evenly into `output_size`, `avg_pool2d` averages the same
    windows and gives the same values bit for bit; otherwise each axis is
    averaged by a product with a matrix of the same windows.
    """

    def __init__(self, output_size: tuple[int, int]) -> None:
        """Pool to `output_size`, (height, width)."""
        super().__init__()
        self.output_size = output_size

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Average (..., height, width) into (..., *output_size)."""
        height, width = features.shape[-2:]
        out_height, out_width = self.output_size
        if height % out_height == 0 and width % out_width == 0:
            return F.avg_pool2d(features, (height // out_height, width // out_width))
        rows = _window_means(height, out_height, features)
        columns = _window_means(width, out_width, features)
        return rows @ features @ columns.T


def _window_means(size: int, out: int, like: torch.Tensor) -> torch.Tensor:
    """Return the (out, size) matrix taking each adaptive pooling window's mean."""
    means = like.new_zeros(out, size)
    for row in range(out):
        start, end = row * size // out, -(-(row + 1) * size // out)
        means[row, start:end] = 1 / (end - start)
    return means


@register_architecture
class BaselineCNN(Architecture):
    """Three conv blocks and a dense head, for images of (channels, height, width).

    Each conv block halves the height and width, so an image must be at least
    8x8. `AdaptiveAvgPool2d((8, 8))` then pools whatever spatial size is left to
    8x8, so the head's input is fixed at 64 * 8 * 8 whatever the image size;
    only the first conv's input channels follow the input shape. The pool is
    this module's, so the network trains deterministically on CUDA when asked.
    """

    name = "baseline_cnn"
    unit = Unit.ITEM
    input_rank = 3
    search_space = SearchSpace(
        learning_rate=FloatRange(1e-5, 1e-2, log=True),
        weight_decay=FloatRange(1e-8, 1e-2, log=True),
        hidden_size=Choice([32, 64, 128, 256]),
        batch_size=Choice([16, 32, 64]),
        dropout_rate=FloatRange(0.2, 0.6),
    )

    def build_network(
        self,
        input_shape: tuple[int, ...],
        num_outputs: int,
        hidden_size: int = 128,
        dropout_rate: float = 0.25,
    ) -> nn.Module:
        """Return the conv blocks, the 8x8 pool and the head."""
        in_channels, _height, _width = input_shape
        blocks: list[nn.Module] = []
        for out_channels in CONV_CHANNELS:
            blocks += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(p=dropout_rate),
            ]
            in_channels = out_channels
        pooled_height, pooled_width = POOLED_SIZE
        return nn.Sequential(
            *blocks,
            AdaptiveAvgPool2d(POOLED_SIZE),
            nn.Flatten(),
            nn.Linear(in_channels * pooled_height * pooled_width, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_size, num_outputs),
        )
