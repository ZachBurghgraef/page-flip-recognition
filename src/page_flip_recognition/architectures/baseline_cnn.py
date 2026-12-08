"""A small convolutional Architecture for classifying a Frame as Flip or Not-flip."""

import lightning as L
import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics.classification import BinaryAccuracy, BinaryPrecision, BinaryRecall


class BaselineCNN(L.LightningModule):
    """Three conv blocks and a dense head that output one Flip logit per Frame."""

    def __init__(
        self,
        in_channels: int = 1,
        hidden_size: int = 128,
        dropout_rate: float = 0.25,
        # Read through self.hparams, which save_hyperparameters() fills in.
        learning_rate: float = 1e-3,  # noqa: ARG002
        weight_decay: float = 1e-4,  # noqa: ARG002
    ) -> None:
        """Build the network; every argument is saved as a hyperparameter."""
        super().__init__()
        self.save_hyperparameters()

        self.network = nn.Sequential(
            # Conv Block 1: 512x512 -> 256x256
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_rate),
            # Conv Block 2: 256x256 -> 128x128
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_rate),
            # Conv Block 3: 128x128 -> 64x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_rate),
            # Pool 64x64 -> 8x8 before flattening
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),
            # Classifier Head (updated to match 64 channels * 8 * 8)
            nn.Linear(64 * 8 * 8, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_size, 1),
        )

        self.val_acc = BinaryAccuracy()
        self.val_recall = BinaryRecall()
        self.val_prec = BinaryPrecision()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return one Flip logit per Frame in the batch."""
        return self.network(features)

    def _shared_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        stage: str,
    ) -> torch.Tensor:
        features, targets = batch
        logits = self(features)

        # Ensure targets are float and match logit shape: (batch_size, 1)
        targets = targets.float().view_as(logits)
        loss = F.binary_cross_entropy_with_logits(logits, targets)

        self.log(
            f"{stage}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=(stage == "val"),
        )

        if stage == "val":
            probs = torch.sigmoid(logits)
            self.val_acc(probs, targets)
            self.val_recall(probs, targets)
            self.val_prec(probs, targets)

            self.log(
                "val_acc",
                self.val_acc,
                on_step=False,
                on_epoch=True,
                prog_bar=(stage == "val"),
            )
            self.log(
                "val_recall",
                self.val_recall,
                on_step=False,
                on_epoch=True,
                prog_bar=(stage == "val"),
            )
            self.log(
                "val_prec",
                self.val_prec,
                on_step=False,
                on_epoch=True,
                prog_bar=(stage == "val"),
            )

        return loss

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Return the training loss for one batch."""
        return self._shared_step(batch, "train")

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Log validation loss, accuracy, recall and precision for one batch."""
        self._shared_step(batch, "val")

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Return AdamW with the saved learning rate and weight decay."""
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
