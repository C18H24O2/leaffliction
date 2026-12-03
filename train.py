import copy
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm

BATCH_SIZE = 64
TRAIN_RATIO = 0.85
VALID_RATIO = 0.15


class CNN(nn.Module):
    def __init__(
        self,
        n_classes: int,
        in_channels: int,
        out_channels: int = 32,
        kernel_size: tuple[int, int] = (3, 3),
    ):
        super().__init__()
        self.nn = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
            ),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels * 2,
                kernel_size=kernel_size,
            ),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Flatten(),
            nn.LazyLinear(out_features=n_classes),
        )

    def forward(self, x: torch.Tensor):
        return self.nn(x)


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

    return arg.parse_args()


def _compute_mean_std(
    dataset_train: Subset,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset_train, batch_size=256)
    channel_sum = torch.zeros(3)
    channel_sum_sq = torch.zeros(3)
    n_pixels = 0
    for X, _ in loader:
        channel_sum += X.sum(dim=(0, 2, 3))
        channel_sum_sq += (X**2).sum(dim=(0, 2, 3))
        n_pixels += X.shape[0] * X.shape[2] * X.shape[3]

    means = channel_sum / n_pixels
    stds = ((channel_sum_sq / n_pixels) - means**2).sqrt()
    return means, stds


def _build_dataset_loaders(
    folder_path: str,
) -> tuple[DataLoader, DataLoader, list[str], torch.Tensor, torch.Tensor]:
    dataset = ImageFolder(folder_path, transform=transforms.ToTensor())
    dataset_train, dataset_valid = random_split(
        dataset,
        [TRAIN_RATIO, VALID_RATIO],
        generator=torch.Generator().manual_seed(42),
    )
    means, stds = _compute_mean_std(dataset_train)
    dataset.transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(means, stds)]
    )
    train_loader = DataLoader(
        dataset_train, batch_size=BATCH_SIZE, shuffle=True
    )
    valid_loader = DataLoader(dataset_valid, batch_size=BATCH_SIZE)

    return train_loader, valid_loader, dataset.classes, means, stds


def save_model(model: CNN, model_output: str):
    Path(model_output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), f=model_output)


def display_accuracy(model: CNN, valid_loader: DataLoader, device: str):
    with torch.no_grad():
        correct = 0
        for X_batch, y_batch in valid_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            y_pred = model(X_batch)
            correct += (y_pred.argmax(dim=1) == y_batch).sum().item()
    accuracy = correct / len(valid_loader.dataset)
    print(f"Validation accuracy: {accuracy:.2f}")


@torch.no_grad()
def evaluate(
    model: CNN,
    valid_loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: str,
) -> float:
    total_loss = 0
    batch_idx = 0
    for X, y in valid_loader:
        batch_idx += 1
        X = X.to(device)
        y = y.to(device)
        y_pred = model(X)
        total_loss += criterion(y_pred, y).item()
    return total_loss / batch_idx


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

        valid_loss = evaluate(model, valid_loader, criterion, device)
        early_stopping.update_best_loss(model, valid_loss)
        print(
            f"best_valid_loss={early_stopping.best_loss:.2f} | "
            f"valid_loss={valid_loss:.2f}"
        )
        if early_stopping.should_stop():
            stopping_reason = f"early stopping (Epoch {epoch}/{max_epoch})"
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
    model = CNN(n_classes, in_channels).to(device)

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
    display_accuracy(model, valid_loader, device)

    # Save model
    save_model(model, args.model_output)


if __name__ == "__main__":
    main()
