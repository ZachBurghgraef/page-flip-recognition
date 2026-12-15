"""How page-flip trains: one Flip logit per Frame, scored as a binary label.

Page-flip's choices, injected into whichever Architecture an Experiment uses:
binary cross-entropy on the logit, AdamW, and the binary classification
metric set.
"""

from ml_framework.training.components import (
    TrainingComponents,
    adamw,
    bce_with_logits,
    binary_classification_metrics,
)

# One output: the Flip logit.
NUM_OUTPUTS = 1

TRAINING_COMPONENTS = TrainingComponents(
    loss=bce_with_logits(),
    optimizer=adamw(),
    metrics=binary_classification_metrics(),
)
