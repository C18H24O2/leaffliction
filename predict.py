#!/usr/bin/env python3
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace

import torch
from PIL import Image
from torchvision import transforms
from torchvision.datasets.folder import default_loader

from leaffliction.cnn import CNN


def _parse_cli() -> Namespace:
    arg = ArgumentParser(
        description="CNN predict program",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )

    arg.add_argument(
        "image_path",
        help="Path to the image to predict",
    )
    arg.add_argument(
        "--model-path",
        help="Path to load the model parameters from",
        type=str,
        default="model.pt",
    )

    return arg.parse_args()


@torch.no_grad()
def _predict(model: CNN, image: Image.Image, classes: list[str]):
    X = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])(image)
    X = X.unsqueeze(0)
    y_pred = model(X).argmax(dim=1).item()
    print(f"Predicted class: {classes[y_pred]}")


def main():
    args = _parse_cli()

    saved_model = torch.load(args.model_path)
    model = CNN(**saved_model["config"])
    model.load_state_dict(saved_model["state"])
    image = default_loader(args.image_path)

    _predict(model, image, saved_model["classes"])


if __name__ == "__main__":
    main()
