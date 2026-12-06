"""The LightningDataModule that feeds Frames to training and validation."""

import lightning as L
from torch.utils.data import DataLoader

from page_flip_recognition.data_loaders.get_data_helpers import (
    LazyImageDataset,
    get_raw_data,
)
from page_flip_recognition.data_loaders.processing_pipelines import (
    test_transform,
    training_transform,
)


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
            transform=training_transform,
        )
        self.test_dataset = LazyImageDataset(
            image_paths=test_df["images"],
            labels=test_df["labels"],
            transform=test_transform,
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
