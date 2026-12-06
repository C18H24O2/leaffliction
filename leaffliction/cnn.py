import torch
from torch import nn


def _block(
    in_channels: int, out_channels: int, kernel_size: tuple[int, int]
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            padding=(kernel_size[0] // 2, kernel_size[1] // 2),
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    means: torch.Tensor
    stds: torch.Tensor

    def __init__(
        self,
        n_classes: int,
        in_channels: int,
        means: torch.Tensor | None = None,
        stds: torch.Tensor | None = None,
        width: int = 32,
        kernel_size: tuple[int, int] = (3, 3),
        p_dropout: float = 0.3,
    ):
        super().__init__()
        widths = [in_channels, width, width * 2, width * 4, width * 8]
        self.net = nn.Sequential(
            *[
                _block(widths[i], widths[i + 1], kernel_size)
                for i in range(len(widths) - 1)
            ],
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p_dropout),
            nn.Linear(widths[-1], n_classes),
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
            "width": width,
            "kernel_size": kernel_size,
        }

    def forward(self, x: torch.Tensor):
        x = x.float() / 255
        x = (x - self.means.view(1, -1, 1, 1)) / (
            self.stds.view(1, -1, 1, 1) + 1e-6
        )
        return self.net(x)
