import torch
from torch import nn


class CNN(nn.Module):
    means: torch.Tensor
    stds: torch.Tensor

    def __init__(
        self,
        n_classes: int,
        in_channels: int,
        means: torch.Tensor | None = None,
        stds: torch.Tensor | None = None,
        out_channels: int = 32,
        kernel_size: tuple[int, int] = (3, 3),
        p_dropout: float = 0.5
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
            nn.Dropout(p_dropout),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels * 2,
                kernel_size=kernel_size,
            ),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Dropout(p_dropout),
            nn.Flatten(),
            nn.LazyLinear(out_features=n_classes),
        )
        self.register_buffer(
            "means", means if means is not None else torch.zeros(in_channels)
        )
        self.register_buffer(
            "stds", stds if stds is not None else torch.ones(in_channels)
        )
        self.config = {
            "n_classes": n_classes,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "kernel_size": kernel_size,
        }

    def forward(self, x: torch.Tensor):
        x = x.float() / 255
        means_reshaped = self.means.view(-1, 1, 1)
        stds_reshaped = self.stds.view(-1, 1, 1)
        X_standardized = (x - means_reshaped) / stds_reshaped
        return self.nn(X_standardized)
