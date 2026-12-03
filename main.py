# import time
# import mlflow
# import mlflow.pytorch
# from mlflow.models import infer_signature
# import torch
# import torch.nn as nn
# from torchmetrics.classification import BinaryAccuracy, BinaryPrecision, BinaryRecall
# from torchview import draw_graph

# # model imports
# from src.modeling.model import FirstNet, TestingNet

# # data imports
# from data_loaders.training_helpers import get_data_loaders
# from data_loaders.get_data_helpers import LazyImageDataset, get_raw_data
# from data_loaders.processing_pipelines import test_transform, training_transform

# ### setup ###

# # setup device
# device = "cuda" if torch.cuda.is_available() else "cpu"

# # hyperparameters
# PARAMS = {
#     "model_name": "TestingNet",
#     "epochs": 1,
#     "batch_size": 32,
#     "learning_rate": 0.001,
#     "momentum": 0.9,
#     "optimizer": "SGD",
#     "criterion": "BCELoss",
#     "device": device,
# }

# # model
# model = TestingNet().to(device, non_blocking=True)

# # dataset
# train_df, test_df = get_raw_data()

# train_dataloader, test_dataloader = get_data_loaders(
#    *get_raw_data(), 
#    test_transform, training_transform, 
#    **PARAMS
#    )

# criterion = nn.BCELoss()
# optimizer = torch.optim.SGD(
#     model.parameters(),
#     lr=PARAMS["learning_rate"],
#     momentum=PARAMS["momentum"],
# )


# def log_model_graph(model, sample_images, stage_name):
#   """Generates a visual PNG architecture graph and logs it to MLflow."""
#   model.eval()
#   try:
#     model_graph = draw_graph(
#         model,
#         input_data=sample_images,
#         expand_nested=True,
#         save_graph=True,
#         filename=f"model_graph_{stage_name}",
#         directory=".",
#     )
#     # Logs model_graph_initial.png / model_graph_final.png directly into MLflow UI
#     mlflow.log_artifact(
#         f"model_graph_{stage_name}.png", artifact_path="model_graphs"
#     )
#   except Exception as e:
#     print(f"Could not render visual graph at {stage_name}: {e}")


# def evaluate(dataloader):
#     accuracy = BinaryAccuracy().to(device)
#     precision = BinaryPrecision().to(device)
#     recall = BinaryRecall().to(device)

#     running_loss = torch.tensor(0.0, device=device)
#     steps = 0

#     model.eval()
#     with torch.no_grad():
#         for images, labels in dataloader:
#             images = images.to(device, non_blocking=True)
#             labels = labels.to(device, non_blocking=True)

#             prediction = model(images)
#             loss = criterion(prediction, labels.float().unsqueeze(1))

#             running_loss += loss.detach()
#             steps += 1

#             preds = (prediction.squeeze(1) >= 0.5).int()
#             accuracy.update(preds, labels)
#             precision.update(preds, labels)
#             recall.update(preds, labels)

#     return {
#         "loss": (running_loss / steps).item(),
#         "accuracy": accuracy.compute().item(),
#         "precision": precision.compute().item(),
#         "recall": recall.compute().item(),
#     }


# def train_and_evaluate(num_epochs):
#     total_start_time = time.perf_counter()

#     # Grab one sample batch to trace the initial model graph
#     sample_images, _ = next(iter(train_dataloader))
#     sample_images = sample_images.to(device)
#     log_model_graph(model, sample_images, stage_name="initial")

#     last_train_metrics = {}
#     last_val_metrics = {}

#     for epoch in range(num_epochs):
#         epoch_start_time = time.perf_counter()
#         print(f"Epoch [{epoch + 1}/{num_epochs}]")
#         model.train()

#         train_acc = BinaryAccuracy().to(device)
#         train_prec = BinaryPrecision().to(device)
#         train_rec = BinaryRecall().to(device)

#         running_loss = torch.tensor(0.0, device=device)
#         steps = 0

#         for images, labels in train_dataloader:
#             images = images.to(device, non_blocking=True)
#             labels = labels.to(device, non_blocking=True)

#             # make prediction and grade it
#             prediction = model(images)
#             loss = criterion(prediction, labels.float().unsqueeze(1))

#             # accumulate loss & training metrics
#             running_loss += loss.detach()
#             steps += 1

#             preds = (prediction.squeeze(1) >= 0.5).int()
#             train_acc.update(preds, labels)
#             train_prec.update(preds, labels)
#             train_rec.update(preds, labels)

#             # update network
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()
#             break
#         # Compute epoch training metrics
#         train_metrics = {
#             "loss": (running_loss / steps).item(),
#             "accuracy": train_acc.compute().item(),
#             "precision": train_prec.compute().item(),
#             "recall": train_rec.compute().item(),
#         }

#         # Compute epoch evaluation (test/val) metrics
#         val_metrics = evaluate(test_dataloader)
#         epoch_duration = time.perf_counter() - epoch_start_time

#         # Log per-epoch metrics to MLflow (step=epoch builds the charts)
#         mlflow.log_metrics(
#             {
#                 "train_loss": train_metrics["loss"],
#                 "train_accuracy": train_metrics["accuracy"],
#                 "train_precision": train_metrics["precision"],
#                 "train_recall": train_metrics["recall"],
#                 "val_loss": val_metrics["loss"],
#                 "val_accuracy": val_metrics["accuracy"],
#                 "val_precision": val_metrics["precision"],
#                 "val_recall": val_metrics["recall"],
#                 "epoch_time_sec": epoch_duration,
#             },
#             step=epoch + 1,
#         )

#         print(
#             f"  Time: {epoch_duration:.2f}s | "
#             f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f} | "
#             f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}"
#         )

#         last_train_metrics = train_metrics
#         last_val_metrics = val_metrics

#     total_duration = time.perf_counter() - total_start_time

#     # Log overall / final summary metrics
#     mlflow.log_metrics(
#         {
#             "final_train_loss": last_train_metrics["loss"],
#             "final_train_accuracy": last_train_metrics["accuracy"],
#             "final_train_precision": last_train_metrics["precision"],
#             "final_train_recall": last_train_metrics["recall"],
#             "final_val_loss": last_val_metrics["loss"],
#             "final_val_accuracy": last_val_metrics["accuracy"],
#             "final_val_precision": last_val_metrics["precision"],
#             "final_val_recall": last_val_metrics["recall"],
#             "total_training_time_sec": total_duration,
#         }
#     )

#     # Log the final model graph in case structure/branches changed during training
#     log_model_graph(model, sample_images, stage_name="final")

#     return last_val_metrics


# if __name__ == "__main__":
#     # Sets up a local SQLite backend so you can easily migrate later
#     mlflow.set_tracking_uri("sqlite:///mlflow.db")
#     mlflow.set_experiment("FirstNet_Classification")

#     with mlflow.start_run(run_name="Testing_run"):
#         mlflow.log_params(PARAMS)

#         final_metrics = train_and_evaluate(PARAMS["epochs"])

#         # Grab a single sample image on CPU for MLflow tracing and schema inference
#         sample_images, _ = next(iter(test_dataloader))
#         input_example = sample_images[:1].cpu()
        
#         with torch.no_grad():
#            sample_output = model(sample_images[:1].to(device))
        
#         signature = infer_signature(input_example.cpu().numpy(), sample_output.cpu().numpy())

#         mlflow.pytorch.log_model(
#             model.cpu(),
#             name="pytorch_model",  # use artifact_path="model" on MLflow < 3.0
#             input_example=input_example.cpu().numpy(),
#             signature = signature,
#         )


#         print("\nFinal Evaluation Metrics:", final_metrics)
