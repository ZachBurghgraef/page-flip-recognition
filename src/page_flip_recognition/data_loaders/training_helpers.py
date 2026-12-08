"""The LightningDataModule that feeds Frames to training and validation."""

import albumentations as A
import lightning as L
from ml_framework.datasets import LazyImageDataset
from ml_framework.pipelines import (
    Channels,
    ImageShape,
    inference_pipeline,
    training_pipeline,
)
from torch.utils.data import DataLoader

from page_flip_recognition.data_loaders.get_data_helpers import get_raw_data

# Page-flip's choices: 512x512 grayscale Frames, augmented in training only.
IMAGE_SHAPE = ImageShape(height=512, width=512, channels=Channels.GRAYSCALE)
AUGMENTATIONS = [
    A.Rotate(limit=90, p=0.5),
    A.HorizontalFlip(p=0.5),
    A.Blur(blur_limit=3, p=0.2),
]
# The Architecture's constructor arguments that must match IMAGE_SHAPE. A plain
# int, so the hyperparameters saved in a checkpoint stay plain values.
ARCHITECTURE_INPUT = {"in_channels": int(IMAGE_SHAPE.channels)}


class PageFlipDataModule(L.LightningDataModule):
    """The provider's Split of the Source Dataset as train and validation loaders."""

    def __init__(
        self,
        batch_size: int = 32,
        num_workers: int = 0,
        # train_model passes the whole run config; the other keys aren't for us.
        **_unused_config: object,
    ) -> None:
        """Load the Frame paths and labels and wrap them in lazy datasets."""
        super().__init__()
        train_df, test_df = get_raw_data()
        self.train_dataset = LazyImageDataset(
            image_paths=train_df["images"],
            labels=train_df["labels"],
            pipeline=training_pipeline(IMAGE_SHAPE, augmentations=AUGMENTATIONS),
        )
        self.test_dataset = LazyImageDataset(
            image_paths=test_df["images"],
            labels=test_df["labels"],
            pipeline=inference_pipeline(IMAGE_SHAPE),
        )
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: str | None = None) -> None:
        """Do nothing: the datasets are built in __init__."""

    def train_dataloader(self) -> DataLoader:
        """Return the shuffled training loader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self) -> DataLoader:
        """Return the validation loader, built from the provider's testing folder."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
