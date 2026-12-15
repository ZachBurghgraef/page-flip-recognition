"""Serve image Items from disk to PyTorch, reading each only when it is indexed."""

import pathlib
from collections.abc import Callable, Iterable

import torch
from torch.utils.data import Dataset


class LazyImageDataset(Dataset):
    """Image Items that are read from disk only when indexed."""

    def __init__(
        self,
        image_paths: Iterable[pathlib.Path],
        labels: Iterable[int],
        pipeline: Callable[[pathlib.Path], torch.Tensor],
    ) -> None:
        """Store Item paths and labels, and the built Data Pipeline variant to run.

        `pipeline` is a BuiltPipeline's `training` or `evaluation`: its Source
        stage reads the Item, so this dataset never decodes anything itself.
        """
        self.image_paths = list(image_paths)
        self.labels = list(labels)
        self.pipeline = pipeline

    def __len__(self) -> int:
        """Return the number of Items."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the Data Pipeline on one Item's path and return it with its label."""
        image = self.pipeline(self.image_paths[index])
        return image, torch.tensor(self.labels[index], dtype=torch.long)
