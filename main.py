import torch
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
import torch.nn as nn
from torchmetrics.classification import BinaryAccuracy, BinaryPrecision, BinaryRecall

# model imports
from src.modeling.model import FirstNet

# data imports
from src.utils.get_data_helpers import get_raw_data, LazyImageDataset
from src.utils.processing_pipelines import training_transform, test_transform

### setup ###

# setup device
device = "cuda" if torch.cuda.is_available() else "cpu"

# observation
writer = SummaryWriter()

# model
model = FirstNet().to(device, non_blocking=True)

# dataset
train_df, test_df = get_raw_data()

train_dataset = LazyImageDataset(image_paths=train_df["images"], labels=train_df['labels'], transform=training_transform)
test_dataset = LazyImageDataset(image_paths=test_df["images"], labels=test_df['labels'], transform=test_transform)

train_dataloader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers = 4,
    pin_memory=False
)

test_dataloader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    pin_memory=False,
)

criterion = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr = 0.001, momentum=.9)

def train(num_epochs):
    global_step = 0
    for epoch in range(num_epochs):
        print(f"Epoch [{epoch + 1}/{num_epochs}]")
        model.train()

        running_loss = torch.tensor(0.0, device=device)
        steps = 0

        for images, labels in train_dataloader:
            print("starting new batch")
            # give to GPU if available
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)


            # make prediciton and grade it
            prediction = model(images)
            loss = criterion(prediction, labels.float().unsqueeze(1))

            # accumulate loss
            running_loss += loss.detach()
            steps += 1

            # update network
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        epoch_loss = (running_loss/steps).item()
        writer.add_scalar("Loss/train_epoch", epoch_loss, epoch)

def evaluate():
    accuracy = BinaryAccuracy().to(device, non_blocking=True)
    precision = BinaryPrecision().to(device, non_blocking=True)
    recall = BinaryRecall().to(device, non_blocking=True)

    model.eval()
    with torch.no_grad():
        for images, labels in test_dataloader:
            prediction = model(images)
            preds = (prediction.squeeze(1) >= 0.5).int()
            accuracy(preds, labels)
            precision(preds, labels)
            recall(preds, labels)

    test_accuracy = accuracy.compute()
    test_precision = precision.compute()
    test_recall = recall.compute()
    return {
        "accuracy": test_accuracy,
        "precision": test_precision,
        "recall": test_recall,
    }

# training
train(1)
writer.flush()
writer.close()

metrics = evaluate()
print("Evaluation Metrics:", metrics)