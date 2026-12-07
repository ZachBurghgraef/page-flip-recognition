"""Read the Source Dataset's Frames and serve them to PyTorch."""

import pathlib
from collections.abc import Callable, Iterable

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# assuming running from root


def get_data_path_from_dir(relative_path: pathlib.Path) -> pd.Series:
    """Return the path of every file in a directory as a pd.Series."""
    return pd.Series(list(relative_path.iterdir()))


def get_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_df, test_df) from data/raw/images, in the provider's own Split.

    Each DataFrame has an `images` column of Frame paths and a `labels` column:
    1 for Flip, 0 for Not-flip.
    """
    base_path = pathlib.Path("data/raw/images")
    raw_test_flip = get_data_path_from_dir(base_path / r"testing/flip")
    raw_test_notflip = get_data_path_from_dir(base_path / r"testing/notflip")
    raw_train_flip = get_data_path_from_dir(base_path / r"training/flip")
    raw_train_notflip = get_data_path_from_dir(base_path / r"training/notflip")
    train_df = pd.DataFrame(
        {
            "images": pd.concat([raw_train_flip, raw_train_notflip], ignore_index=True),
            "labels": pd.concat(
                [
                    pd.Series(1, index=raw_train_flip.index),
                    pd.Series(0, index=raw_train_notflip.index),
                ],
                ignore_index=True,
            ),
        }
    )
    test_df = pd.DataFrame(
        {
            "images": pd.concat([raw_test_flip, raw_test_notflip], ignore_index=True),
            "labels": pd.concat(
                [
                    pd.Series(1, index=raw_test_flip.index),
                    pd.Series(0, index=raw_test_notflip.index),
                ],
                ignore_index=True,
            ),
        }
    )

    return train_df, test_df


class LazyImageDataset(Dataset):
    """Frames that are read from disk only when indexed."""

    def __init__(
        self,
        image_paths: Iterable[pathlib.Path],
        labels: Iterable[int],
        transform: Callable[..., dict] | None = None,
    ) -> None:
        """Store Frame paths and labels; `transform` is a Data Pipeline."""
        self.image_paths = list(image_paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of Frames."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[np.ndarray | torch.Tensor, torch.Tensor]:
        """Read, convert to RGB and transform one Frame; return it with its label."""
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
