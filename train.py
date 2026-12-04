#!/usr/bin/env python3

import copy
from argparse import (
    ArgumentDefaultsHelpFormatter,
    ArgumentParser,
    Namespace,
    ArgumentTypeError
)
import os
from pathlib import Path

from leaffliction.datasetTransformer import DatasetTransformer
from leaffliction.transformations import (
    transform_analyze,
    transform_mask,
    transform_roi
)
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from leaffliction.cnn import CNN

BATCH_SIZE = 64
TRAIN_RATIO = 0.85
VALID_RATIO = 0.15


class EarlyStopping:
    def __init__(self, patience: int):
        self.patience = patience
        self.best_loss = float("inf")
        self.count = patience
        self.best_parameters: dict | None = None

    def should_stop(self) -> bool:
        return self.count == 0

    def update_best_loss(self, model: CNN, loss: float) -> None:
        if loss < self.best_loss:
            self.best_loss = loss
            self.count = self.patience
            self.best_parameters = copy.deepcopy(model.state_dict())
        else:
            self.count -= 1

    def restore_best_parameters(self, model: CNN):
        if self.best_parameters is not None:
            model.load_state_dict(self.best_parameters)


def _check_dropout_value(value: str) -> float:
    f = float(value)
    if f < 0 or f > 1:
        raise ArgumentTypeError(
            "Dropout value must be a float between 0 and 1"
        )
    return f


def _parse_cli() -> Namespace:
    arg = ArgumentParser(
        description="CNN training program",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )

    arg.add_argument(
        "path",
        help=(
            "Path to the directory containing the images to be fed to the CNN"
        ),
    )
    arg.add_argument(
        "--model-output",
        help="Path to save the model parameters to",
        type=str,
        default="model.pt",
    )
    arg.add_argument(
        "--learning-rate",
        help="Learning rate used for training",
        type=float,
        default=0.001,
    )
    arg.add_argument(
        "--patience",
        help="Patience used for early stopping",
        type=int,
        default=20,
    )
    arg.add_argument(
        "--dropout",
        help="Dropout probability to prevent overfitting",
        type=_check_dropout_value,
        default=0.5,
    )

    return arg.parse_args()


def _compute_mean_std(
    dataset_train: Subset,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset_train, batch_size=256)
    n_channels = dataset_train[0][0].shape[0]
    channel_sum = torch.zeros(n_channels)
    channel_sum_sq = torch.zeros(n_channels)
    n_pixels = 0
    for X, _ in loader:
        X = X.float() / 255
        channel_sum += X.sum(dim=(0, 2, 3))
        channel_sum_sq += (X**2).sum(dim=(0, 2, 3))
        n_pixels += X.shape[0] * X.shape[2] * X.shape[3]

    means = channel_sum / n_pixels
    stds = ((channel_sum_sq / n_pixels) - means**2).sqrt()
    return means, stds


def _transform_dataset(dataset: ImageFolder):
    loader = DataLoader(dataset, batch_size=32)
    X, y = zip(*tqdm(loader, desc="Transforming images"))
    return TensorDataset(torch.cat(X), torch.cat(y))


def _build_dataset_loaders(
    folder_path: str,
) -> tuple[DataLoader, DataLoader, list[str], torch.Tensor, torch.Tensor]:
    dataset = ImageFolder(
        folder_path,
        transform=transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
            # DatasetTransformer([
            #     transform_mask,
            #     transform_roi,
            #     transform_analyze
            # ])
        ])
    )
    transformed_dataset = _transform_dataset(dataset)
    dataset_train, dataset_valid = random_split(
        transformed_dataset,
        [TRAIN_RATIO, VALID_RATIO],
        generator=torch.Generator().manual_seed(42),
    )
    means, stds = _compute_mean_std(dataset_train)
    train_loader = DataLoader(
        dataset_train, batch_size=BATCH_SIZE, shuffle=True
    )
    valid_loader = DataLoader(dataset_valid, batch_size=BATCH_SIZE)

    return train_loader, valid_loader, dataset.classes, means, stds


def save_model(model: CNN, model_output: str, classes: list[str]):
    Path(model_output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "classes": classes,
            "config": model.config,
            "state": model.state_dict(),
        },
        f=model_output,
    )


@torch.no_grad()
def evaluate(
    model: CNN,
    valid_loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: str,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0
    batch_idx = 0
    correct = 0
    for X, y in valid_loader:
        batch_idx += 1
        X = X.to(device)
        y = y.to(device)
        y_pred = model(X)
        total_loss += criterion(y_pred, y).item()
        correct += (y_pred.argmax(dim=1) == y).sum().item()
    accuracy = correct / len(valid_loader.dataset)
    valid_loss = total_loss / batch_idx
    model.train()
    return valid_loss, accuracy


def train(
    model: CNN,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    lr: float,
    patience: int,
    device: str,
) -> str:
    max_epoch = 100
    early_stopping = EarlyStopping(patience=patience)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    stopping_reason = "max epoch reached"
    for epoch in range(max_epoch):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{max_epoch}")
        for X, y in pbar:
            X, y = X.to(device), y.to(device)
            y_pred = model(X)
            loss = criterion(y_pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pbar.set_postfix(train_loss=f"{loss.item():.2f}")

        valid_loss, accuracy = evaluate(model, valid_loader, criterion, device)
        early_stopping.update_best_loss(model, valid_loss)
        print(
            f"best_valid_loss={early_stopping.best_loss:.2f} | "
            f"valid_loss={valid_loss:.2f} | "
            f"accuracy={accuracy:.2f}"
        )
        if early_stopping.should_stop():
            stopping_reason = f"early stopping (Epoch {epoch + 1}/{max_epoch})"
            break

    early_stopping.restore_best_parameters(model)

    return stopping_reason


def main():
    args = _parse_cli()

    # Dataset
    train_loader, valid_loader, classes, means, stds = _build_dataset_loaders(
        args.path
    )

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Model
    n_classes = len(classes)
    in_channels = train_loader.dataset[0][0].shape[0]
    model = CNN(
        n_classes, in_channels,
        means, stds,
        p_dropout=args.dropout
    ).to(device)

    # Train model
    stopping_reason = train(
        model,
        train_loader,
        valid_loader,
        args.learning_rate,
        args.patience,
        device,
    )
    print(f"\nStopping reason: {stopping_reason}\n")

    # Evaluate
    _, accuracy = evaluate(model, valid_loader, nn.CrossEntropyLoss(), device)
    print(f"Validation accuracy: {accuracy:.2f}")

    # Save model
    save_model(model, args.model_output, classes)


if __name__ == "__main__":
    main()
