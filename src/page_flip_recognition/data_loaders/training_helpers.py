"""The LightningDataModule that feeds Frames to training and validation."""

import albumentations as A
import lightning as L
from ml_framework.datasets import LazyImageDataset
from ml_framework.pipelines import (
    DataPipeline,
    PipelineStage,
    StageKind,
    albumentations_stage,
    grayscale,
    image_source,
    normalize,
    resize,
)
from torch.utils.data import DataLoader

from page_flip_recognition.data_loaders.get_data_helpers import get_raw_data
from page_flip_recognition.training_components import NUM_OUTPUTS


def _augmentation(transform: type[A.BasicTransform], **params: object) -> PipelineStage:
    return albumentations_stage(
        transform, kind=StageKind.AUGMENTATION, version=1, **params
    )


# Page-flip's choices: grayscale Frames resized to 512x512, augmented in training
# only, between the resize and the normalize.
DATA_PIPELINE = DataPipeline(
    [
        image_source(),
        grayscale(),
        resize(height=512, width=512),
        _augmentation(A.Rotate, limit=90, p=0.5),
        _augmentation(A.HorizontalFlip, p=0.5),
        _augmentation(A.Blur, blur_limit=3, p=0.2),
        normalize(mean=0.5, std=0.5),
    ]
)
BUILT_PIPELINE = DATA_PIPELINE.build()
IMAGE_SHAPE = BUILT_PIPELINE.output_shape
# What every Architecture is built from: the Data Pipeline's computed
# per-example tensor shape, (channels, height, width), and one Flip logit out.
ARCHITECTURE_INPUT = {
    "input_shape": IMAGE_SHAPE.tensor_shape,
    "num_outputs": NUM_OUTPUTS,
}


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
            pipeline=BUILT_PIPELINE.training,
        )
        self.test_dataset = LazyImageDataset(
            image_paths=test_df["images"],
            labels=test_df["labels"],
            pipeline=BUILT_PIPELINE.evaluation,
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
