import os
import pathlib

import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset

# assuming running from root


def get_data_path_from_dir(relative_path: pathlib.Path) -> pd.Series:
    """Load all pictures from a directory into a pd.Series"""
    return pd.Series([relative_path / file for file in os.listdir(relative_path)])


def get_raw_data():
    """Returns raw data from data/raw/images in a tuple of tuple(train_df, test_df)"""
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
    def __init__(self, image_paths, labels, transform=None):
        """Will lazily store and load images"""
        self.image_paths = list(image_paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        # lazy load when indexed
        img_path = self.image_paths[index]

        # Albumentations expects RGB/BGR NumPy arrays while cv2 reads as BGR
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Failed to load image at: {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        label = self.labels[index]

        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]
        return image, torch.tensor(label, dtype=torch.long)
