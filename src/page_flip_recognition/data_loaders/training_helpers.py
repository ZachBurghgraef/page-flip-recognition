"""page-flip's Data Pipeline, and the input shape it gives every Architecture."""

import albumentations as A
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
