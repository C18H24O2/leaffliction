from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace

from matplotlib import pyplot as plt

from torchvision import transforms
from torchvision.datasets import ImageFolder


def _build_dataset(folder_path: str) -> ImageFolder:
    dataset = ImageFolder(folder_path, transform=transforms.ToTensor())

    return dataset


def _parse_cli() -> Namespace:
    arg = ArgumentParser(
        description="Display or generate leaf image augmentations.",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )

    arg.add_argument(
        "path",
        help=(
            "Path to the directory containing the images to be fed to the CNN"
        ),
    )

    return arg.parse_args()


def main():
    args = _parse_cli()

    dataset = _build_dataset(args.path)
    for i, elem in enumerate(dataset):
        print(elem[0].shape)
        print(type(elem))
        break


if __name__ == "__main__":
    main()
