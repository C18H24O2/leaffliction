#!/usr/bin/env python3

import copy
import sys
from argparse import (
    ArgumentDefaultsHelpFormatter,
    ArgumentParser,
    ArgumentTypeError,
    Namespace,
)
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from leaffliction.cnn import CNN
from leaffliction.dataset import load_tensors
from leaffliction.preprocess import PREPROCESS_MODES, n_channels
from leaffliction.splits import collect_samples, split_samples

BATCH_SIZE = 64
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


def _fail(message: str) -> int:
    print(f"Error: {message}", file=sys.stderr)
    return 1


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
        default="models/model.pt",
    )
    arg.add_argument(
        "--preprocess",
        help=(
            "Transformation applied to every image before the CNN: "
            "'none' = raw image, 'mask' = background removed, "
            "'mask-lesion' = background removed + lesion mask channel"
        ),
        choices=PREPROCESS_MODES,
        default="mask-lesion",
    )
    arg.add_argument(
        "--image-size",
        help="Images are resized to size x size before training",
        type=int,
        default=128,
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
        help="Dropout probability before the classifier",
        type=_check_dropout_value,
        default=0.3,
    )
    arg.add_argument(
        "--seed",
        help="Seed for the train / validation split and the weights",
        type=int,
        default=42,
    )

    return arg.parse_args()


def _compute_mean_std(
    dataset_train: TensorDataset,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset_train, batch_size=256)
    n_ch = dataset_train.tensors[0].shape[1]
    channel_sum = torch.zeros(n_ch, dtype=torch.float64)
    channel_sum_sq = torch.zeros(n_ch, dtype=torch.float64)
    n_pixels = 0
    for X, _ in loader:
        X = X.double() / 255
        channel_sum += X.sum(dim=(0, 2, 3))
        channel_sum_sq += (X**2).sum(dim=(0, 2, 3))
        n_pixels += X.shape[0] * X.shape[2] * X.shape[3]

    means = channel_sum / n_pixels
    stds = ((channel_sum_sq / n_pixels) - means**2).clamp_min(0).sqrt()
    return means.float(), stds.float()


def _build_dataset_loaders(
    args: Namespace,
) -> tuple[DataLoader, DataLoader, list[str], torch.Tensor, torch.Tensor]:
    samples, classes = collect_samples(Path(args.path))
    train_samples, valid_samples = split_samples(
        samples, VALID_RATIO, args.seed
    )
    if not valid_samples:
        raise ValueError(
            "validation set is empty: the dataset is too small."
        )
    print(
        f"{len(classes)} classes | {len(train_samples)} train images | "
        f"{len(valid_samples)} validation images (originals only)"
    )
    dataset_train = load_tensors(
        train_samples, args.preprocess, args.image_size, "Preprocess train"
    )
    dataset_valid = load_tensors(
        valid_samples, args.preprocess, args.image_size, "Preprocess valid"
    )
    means, stds = _compute_mean_std(dataset_train)
    train_loader = DataLoader(
        dataset_train, batch_size=BATCH_SIZE, shuffle=True
    )
    valid_loader = DataLoader(dataset_valid, batch_size=BATCH_SIZE)

    return train_loader, valid_loader, classes, means, stds


def save_model(
    model: CNN,
    model_output: str,
    classes: list[str],
    preprocess: dict,
):
    Path(model_output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "classes": classes,
            "config": model.config,
            "preprocess": preprocess,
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


@torch.no_grad()
def report_per_class(
    model: CNN,
    valid_loader: DataLoader,
    classes: list[str],
    device: str,
) -> None:
    model.eval()
    correct = torch.zeros(len(classes))
    total = torch.zeros(len(classes))
    for X, y in valid_loader:
        pred = model(X.to(device)).argmax(dim=1).cpu()
        for label in range(len(classes)):
            selected = y == label
            total[label] += selected.sum()
            correct[label] += (pred[selected] == label).sum()
    model.train()
    for label, name in enumerate(classes):
        n = int(total[label])
        ok = int(correct[label])
        rate = ok / n if n else float("nan")
        print(f"  {name:<30} {rate:6.1%} ({ok}/{n})")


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
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=3
    )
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
        scheduler.step(valid_loss)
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


def main() -> int:
    args = _parse_cli()
    path = Path(args.path)
    if not path.is_dir():
        return _fail(f"'{path}' is not a directory.")
    torch.manual_seed(args.seed)

    # Dataset
    try:
        train_loader, valid_loader, classes, means, stds = (
            _build_dataset_loaders(args)
        )
    except ValueError as error:
        return _fail(str(error))

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Model
    model = CNN(
        len(classes),
        n_channels(args.preprocess),
        means,
        stds,
        p_dropout=args.dropout,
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
    print(f"Validation accuracy: {accuracy:.2%}")
    report_per_class(model, valid_loader, classes, device)

    # Save model
    save_model(
        model,
        args.model_output,
        classes,
        {"mode": args.preprocess, "size": args.image_size},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
