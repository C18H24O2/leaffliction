import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from leaffliction.images import image_subfolders, list_image_files
from leaffliction.preprocess import split_augmentation


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    group: str
    augmented: bool


def collect_samples(root: Path) -> tuple[list[Sample], list[str]]:
    folders = image_subfolders(root)
    if not folders:
        raise ValueError(f"No class sub-directories with images in '{root}'.")
    samples = []
    for label, folder in enumerate(folders):
        for file in list_image_files(folder):
            base, augmented = split_augmentation(file.stem)
            samples.append(
                Sample(file, label, f"{folder.name}/{base}", augmented)
            )
    return samples, [folder.name for folder in folders]


def split_samples(
    samples: list[Sample], valid_ratio: float, seed: int
) -> tuple[list[Sample], list[Sample]]:
    groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        groups[sample.group].append(sample)

    keys_by_label: dict[int, list[str]] = defaultdict(list)
    for key, members in groups.items():
        keys_by_label[members[0].label].append(key)

    rng = random.Random(seed)
    train: list[Sample] = []
    valid: list[Sample] = []
    for label in sorted(keys_by_label):
        keys = sorted(keys_by_label[label])
        rng.shuffle(keys)
        n_valid = round(len(keys) * valid_ratio)
        for index, key in enumerate(keys):
            if index < n_valid:
                valid += [s for s in groups[key] if not s.augmented]
            else:
                train += groups[key]
    return train, valid
