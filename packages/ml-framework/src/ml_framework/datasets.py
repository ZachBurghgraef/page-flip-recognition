"""Serve image Items from disk to PyTorch, reading each only when it is indexed."""

import pathlib
from collections.abc import Callable, Iterable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class LazyImageDataset(Dataset):
    """Image Items that are read from disk only when indexed."""

    def __init__(
        self,
        image_paths: Iterable[pathlib.Path],
        labels: Iterable[int],
        transform: Callable[..., dict] | None = None,
    ) -> None:
        """Store Item paths and labels; `transform` is a Data Pipeline."""
        self.image_paths = list(image_paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of Items."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[np.ndarray | torch.Tensor, torch.Tensor]:
        """Read, convert to RGB and transform one Item; return it with its label."""
        # lazy load when indexed
        img_path = self.image_paths[index]

        # Albumentations expects RGB/BGR NumPy arrays while cv2 reads as BGR
        image = cv2.imread(str(img_path))
        if image is None:
            msg = f"Failed to load image at: {img_path}"
            raise FileNotFoundError(msg)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        label = self.labels[index]

        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]
        return image, torch.tensor(label, dtype=torch.long)
