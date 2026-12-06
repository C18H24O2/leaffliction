import os

import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from leaffliction.images import read_image
from leaffliction.preprocess import preprocess
from leaffliction.splits import Sample


class LeafDataset(Dataset):
    def __init__(self, samples: list[Sample], mode: str, size: int):
        self.samples = samples
        self.mode = mode
        self.size = size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        array = preprocess(read_image(sample.path), self.mode, self.size)
        return torch.from_numpy(array).permute(2, 0, 1).contiguous(), (
            sample.label
        )


def load_tensors(
    samples: list[Sample], mode: str, size: int, desc: str
) -> TensorDataset:
    loader = DataLoader(
        LeafDataset(samples, mode, size),
        batch_size=64,
        num_workers=min(8, os.cpu_count() or 1),
    )
    X, y = zip(*tqdm(loader, desc=desc))
    return TensorDataset(torch.cat(X), torch.cat(y))
