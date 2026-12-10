"""A small convolutional Architecture for images."""

from torch import nn

from ml_framework.architectures.base import Architecture
from ml_framework.architectures.registry import register_architecture
from ml_framework.architectures.search_space import Choice, FloatRange, SearchSpace
from ml_framework.profile import Unit

CONV_CHANNELS = (16, 32, 64)
POOLED_SIZE = (8, 8)


@register_architecture
class BaselineCNN(Architecture):
    """Three conv blocks and a dense head, for images of (channels, height, width).

    Each conv block halves the height and width, so an image must be at least
    8x8. `AdaptiveAvgPool2d((8, 8))` then pools whatever spatial size is left to
    8x8, so the head's input is fixed at 64 * 8 * 8 whatever the image size;
    only the first conv's input channels follow the input shape.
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
            nn.AdaptiveAvgPool2d(POOLED_SIZE),
            nn.Flatten(),
            nn.Linear(in_channels * pooled_height * pooled_width, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_size, num_outputs),
        )
