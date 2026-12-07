"""The Data Pipelines that turn a Frame into model input, built with Albumentations."""

import albumentations as A
from albumentations.pytorch import ToTensorV2

base_transforms = [
    A.ToGray(num_output_channels=1, p=1),
    A.Resize(512, 512),
]

# untouched example pipeline
training_transform = A.Compose(
    [
        *base_transforms,
        A.Rotate(limit=90, p=0.5),
        A.HorizontalFlip(p=0.5),
        A.Blur(blur_limit=3, p=0.2),
        A.Normalize(mean=(0.5,), std=(0.5,)),
        ToTensorV2(),
    ]
)


test_transform = A.Compose(
    [
        *base_transforms,
        A.Normalize(mean=(0.5,), std=(0.5,)),
        ToTensorV2(),
    ]
)
