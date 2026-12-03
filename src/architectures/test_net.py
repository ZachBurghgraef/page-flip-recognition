import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

# expecting image size of 512, 512
class FirstNet(nn.Module):
    def __init__(self):
        super(FirstNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        
        self.conv2 = nn.Conv2d(32, 64, 3, 1)

        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout(0.5)

        self.adaptive_pool = nn.AdaptiveAvgPool2d((254, 254))

        self.fc1 = nn.Linear(64 * 254 * 254, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        # input of 32, 1, 512, 512
        x = F.relu(self.conv1(x)) # transform to size of 32, 32, 510, 510
        x = F.relu(self.conv2(x)) # transform to size of 32, 64, 508, 508

        x = self.adaptive_pool(x) # transform to size of 32, 64, 254, 254

        x = self.dropout1(x)
        x = torch.flatten(x, 1)

        x = self.fc1(x)
        x = F.relu(x)

        x = self.dropout2(x)
        x = self.fc2(x)

        output = torch.sigmoid(x)
        return output


import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import BinaryAccuracy, BinaryRecall, BinaryPrecision


class TestingNet(L.LightningModule):
    def __init__(
        self,
        in_channels: int = 1,
        hidden_size: int = 128,
        dropout_rate: float = 0.25,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
    ):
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
            nn.Linear(hidden_size, 1)
        )

        self.val_acc = BinaryAccuracy()
        self.val_recall = BinaryRecall()
        self.val_prec = BinaryPrecision()

    def forward(self, features):
        return self.network(features)

    def _shared_step(self, batch, stage: str):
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
            self.val_acc(probs,targets)
            self.val_recall(probs,targets)
            self.val_prec(probs,targets)
        
            self.log("val_acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=(stage=="val"))
            self.log("val_recall", self.val_recall, on_step=False, on_epoch=True, prog_bar=(stage=="val"))
            self.log("val_prec", self.val_prec, on_step=False, on_epoch=True, prog_bar=(stage=="val"))

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )


if __name__ == '__main__':
    my_nn = FirstNet()
    print(my_nn)