from torch.utils.data import DataLoader
import lightning as L

from data_loaders.processing_pipelines import training_transform, test_transform
from data_loaders.get_data_helpers import LazyImageDataset, get_raw_data

def get_data_loaders(train_df, test_df, training_transform, test_transform, **PARAMS):
    train_dataset = LazyImageDataset(
        image_paths=train_df["images"],
        labels=train_df["labels"],
        transform=training_transform,
    )
    test_dataset = LazyImageDataset(
        image_paths=test_df["images"],
        labels=test_df["labels"],
        transform=test_transform,
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=PARAMS.get("batch_size", 16),
        shuffle=True,
        num_workers=4,
        # pin_memory=(device == "cuda"),
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=PARAMS.get("batch_size", 16),
        shuffle=False,
        num_workers=4,
        # pin_memory=(device == "cuda"),
    )

    return train_dataloader, test_dataloader

class PageFlipDataModule(L.LightningDataModule):
    def __init__(self, batch_size: int = 32, num_workers: int = 0, **params):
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

    def setup(self, stage=None):
        pass

    def train_dataloader(self):
        return DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                # pin_memory=(device == "cuda"),
            )

    def val_dataloader(self):
        return DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                # pin_memory=(device == "cuda"),
            )